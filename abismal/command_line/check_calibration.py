"""
Calibration check for a trained abismal model: the probability integral transform (PIT) of held-out reflections.

For each held-out observation, u = P(I_pred <= I_obs) under the model's predictive distribution. If the predictions are
calibrated, u is uniform on [0, 1], so a histogram of u should be flat. A U shape means the predictions are too narrow,
a hump too wide, a slope a bias, and one empty tail with the other full a wrong shape or an offset.

The held-out rows are the ones --holdout-reflections kept out of training (they still fit the error model's a and b,
so the overall width is slightly flattered; --rows test uses a --test-fraction split that trained nothing). The rows
are split by predicted signal p/sigma (fixed bins), by resolution and by image strength (quartiles of each).

Writes, into --out (default RUN_DIR/calibration):
    calibration_summary.csv  one row per epoch, split and stratum: n, mean u, and the fractions in the middle half
                          and in the 5% and 1% tails (ideal .5, .5, .05, .01)
    calibration_epoch_N.npz  the per-row values: u, p, sigma, d, image I/sigma
    calibration_epoch_N.png  histograms
"""
import glob
import math
import os
import re

import numpy as np

PSIG_EDGES = (1., 4., 16.)
QUARTILE_NAMES = {'psig': ('p/σ < 1', 'p/σ 1–4', 'p/σ 4–16', 'p/σ ≥ 16')}


def predictive(likelihood, ipred, sigiobs):
    """
    The model's predictive distribution for each observation, from its Monte Carlo predictions.

    ipred is (rows, samples) and sigiobs (rows, 1). Returns a scipy.stats family (standardized: location 0, scale 1)
    and, as float64 numpy arrays, the per-sample locations and scales (rows, samples) of the mixture
    (1/S)·Σ_k f((I − loc_k) / scale_k), and the plugin location and scale (rows,): the family about the sample mean
    with scale² equal to the noise variance plus the samples' variance, as Ev11's held-out score uses.
    """
    import torch
    from scipy import stats
    from abismal.likelihood import Ev11Likelihood
    # On the likelihood's device: collect() hands back CPU tensors, while a model loaded onto a GPU keeps its error
    # model's parameters (Ev11's a and b) there.
    dev = next(iter(list(likelihood.parameters()) + list(likelihood.buffers())), ipred).device
    ipred = ipred.detach().double().to(dev)
    sig = sigiobs.detach().double().to(dev)
    spread = ipred.var(-1, correction=1)
    if isinstance(likelihood, Ev11Likelihood):
        nu = likelihood.degrees_of_freedom
        family = stats.norm if nu is None else stats.t(float(nu))
        loc = ipred
        scale = torch.sqrt(likelihood._sample_variance(ipred, sig).detach())
        plug_scale = torch.sqrt(likelihood.variance(ipred, sig).detach().reshape(-1) + spread)
    else:
        d = likelihood._likelihood(ipred, sig.expand_as(ipred))
        if isinstance(d, torch.distributions.StudentT):
            family = stats.t(float(d.df.reshape(-1)[0]))
        elif isinstance(d, torch.distributions.Normal):
            family = stats.norm
        elif isinstance(d, torch.distributions.Laplace):
            family = stats.laplace
        else:
            raise ValueError(f"no PIT for a {type(d).__name__} likelihood")
        loc, scale = ipred, d.scale.double()
        plug_scale = torch.sqrt(scale.mean(-1) ** 2 + spread)
    return (family, loc.cpu().numpy(), scale.cpu().numpy(), loc.mean(-1).cpu().numpy(), plug_scale.cpu().numpy())


def pit_values(family, iobs, loc, scale, chunk=100000):
    """u = mean over the last axis of family.cdf((iobs − loc) / scale); iobs (rows,), loc and scale (rows,) or (rows, S)."""
    iobs = np.asarray(iobs, dtype=np.float64)
    if np.ndim(loc) == 1:
        return family.cdf((iobs - loc) / scale)
    u = np.empty(len(iobs))
    for i in range(0, len(iobs), chunk):
        s = slice(i, i + chunk)
        u[s] = family.cdf((iobs[s, None] - loc[s]) / scale[s]).mean(-1)
    return u


def summarize(u):
    """n, mean u, and the fractions in the middle half and the 5% and 1% tails (ideal .5, .5, .05, .05, .01, .01)."""
    u = np.asarray(u)
    return {'n': len(u), 'mean': u.mean() if len(u) else np.nan,
            'middle50': np.mean((u > .25) & (u < .75)), 'below5': np.mean(u < .05), 'above95': np.mean(u > .95),
            'below1': np.mean(u < .01), 'above99': np.mean(u > .99)}


def strata(rows):
    """[(split, label, mask)]: all rows, then p/σ in fixed bins and resolution and image strength in quartiles."""
    out = [('all', 'all rows', np.ones(len(rows['u']), bool))]
    psig = rows['p'] / rows['sigma']
    lab = np.searchsorted(PSIG_EDGES, psig, side='right')
    out += [('psig', QUARTILE_NAMES['psig'][k], lab == k) for k in range(4)]
    for split, x, fmt in (('resolution', rows['d'], '{:.2f}–{:.2f} Å'), ('strength', rows['image_isig'], 'I/σ {:.1f}–{:.1f}')):
        q = np.quantile(x, [0, .25, .5, .75, 1])
        lab = np.clip(np.searchsorted(q, x, side='right') - 1, 0, 3)
        # Resolution runs from low to high (d falling), strength from weak to strong.
        for k in ((3, 2, 1, 0) if split == 'resolution' else range(4)):
            lo, hi = (q[k + 1], q[k]) if split == 'resolution' else (q[k], q[k + 1])
            out.append((split, fmt.format(lo, hi), lab == k))
    return out


def collect(model, stream, device, rows='heldout'):
    """One pass of `stream` through `model` (eval mode); the rows' predictions, observations and covariates."""
    import torch
    keep = {k: [] for k in ('ipred', 'iobs', 'sigiobs', 'd', 'image_isig')}

    def observer(ipred, iobs, sigiobs, valid, context, inputs):
        valid = valid.reshape(-1).bool() & torch.isfinite(ipred).all(-1)
        if rows == 'heldout':
            if context is None:
                raise ValueError("this run has no held-out reflections (--holdout-reflections); try --rows test")
            m = valid & (context.reshape(-1) <= 0)
            ctx = (context.reshape(-1) > 0).double()
        else:
            m = valid
            ctx = torch.ones_like(valid, dtype=torch.float64)
        img = inputs.image_id.reshape(-1)
        I, s = iobs.reshape(-1).double(), sigiobs.reshape(-1).double()
        isig = torch.where(s > 0, I / s, 0.) * ctx
        n = torch.zeros(inputs.num_images, dtype=torch.float64, device=I.device).index_add_(0, img, ctx)
        tot = torch.zeros(inputs.num_images, dtype=torch.float64, device=I.device).index_add_(0, img, isig)
        keep['ipred'].append(ipred[m].detach().cpu())
        keep['iobs'].append(iobs.reshape(-1)[m].detach().cpu())
        keep['sigiobs'].append(sigiobs.reshape(-1)[m].detach().cpu())
        keep['d'].append(inputs.resolution.reshape(-1)[m].detach().cpu())
        keep['image_isig'].append((tot / n.clamp_min(1))[img][m].cpu())

    model.observer = observer
    model.eval()
    try:
        with torch.no_grad():
            for batch in stream:
                model(batch.map(lambda a: torch.as_tensor(a).to(device)), training=False)
    finally:
        model.observer = None
    return {k: torch.cat(v) for k, v in keep.items()}


def run_pit(model, stream, device, rows='heldout', mixture=False):
    """The PIT of one model's rows: a dict of per-row arrays (u, p, sigma, d, image_isig)."""
    c = collect(model, stream, device, rows)
    if len(c['iobs']) == 0:
        raise ValueError(f"no {rows} rows were found")
    family, loc, scale, ploc, pscale = predictive(model.likelihood, c['ipred'], c['sigiobs'][:, None])
    I = c['iobs'].double().numpy()
    u = pit_values(family, I, loc, scale) if mixture else pit_values(family, I, ploc, pscale)
    # p is the model's own prediction s·Î, the mean over samples.
    p = c['ipred'].double().mean(-1).numpy()
    return {'u': u, 'p': p, 'sigma': c['sigiobs'].double().numpy(), 'd': c['d'].double().numpy(),
            'image_isig': c['image_isig'].numpy()}


def plot(rows, path, title, bins=20):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    st = strata(rows)
    groups = [('psig', 'Predicted p/σ'), ('resolution', 'Resolution'), ('strength', 'Image mean I/σ')]
    fig, axes = plt.subplots(len(groups), 5, figsize=(15, 3 * len(groups)), sharex=True, sharey=True)
    allrow = st[0]
    for r, (split, name) in enumerate(groups):
        cells = [allrow] + [s for s in st if s[0] == split]
        for c, (_, label, m) in enumerate(cells):
            ax = axes[r, c]
            u = rows['u'][m]
            n = len(u)
            if n:
                dens = np.histogram(u, bins, (0, 1))[0] / (n / bins)
                sd = math.sqrt((1 - 1 / bins) / (n / bins))
                ax.axhspan(1 - 2 * sd, 1 + 2 * sd, color='C0', alpha=.12, lw=0)
                ax.bar((np.arange(bins) + .5) / bins, dens, width=.9 / bins, color='C0')
            ax.axhline(1, color='k', ls='--', lw=.8)
            ax.set_title(f"{label if c else 'All rows'}\nn={n:,}", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{name}\ndensity")
    for ax in axes[-1]:
        ax.set_xlabel('u')
    axes[0, 0].set_ylim(0, 2.2)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def find_checkpoints(target, epochs):
    """[(epoch, path)] for a run directory (epoch_N.pt files) or a single checkpoint."""
    if os.path.isfile(target):
        m = re.search(r'epoch_(\d+)\.pt$', target)
        return [(int(m.group(1)) if m else -1, target)]
    found = sorted((int(re.search(r'epoch_(\d+)\.pt$', p).group(1)), p) for p in glob.glob(os.path.join(target, 'epoch_*.pt')))
    if not found:
        raise FileNotFoundError(f"no epoch_N.pt checkpoints in {target}")
    if epochs is None:
        return found[-1:]
    if epochs == ['all']:
        return found
    want = {int(e) for e in epochs}
    picked = [f for f in found if f[0] in want]
    missing = want - {e for e, _ in picked}
    if missing:
        raise FileNotFoundError(f"no checkpoint for epoch(s) {sorted(missing)} in {target}")
    return picked


def main(args=None):
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__.split('\n\n')[1], epilog=__doc__.split('\n\n', 2)[2])
    parser.add_argument("target", help="An abismal output directory (uses its epoch_N.pt checkpoints) or one checkpoint.")
    parser.add_argument("--epochs", nargs='+', default=None,
                        help="Epochs to check, or 'all'. Default: the last one.")
    parser.add_argument("--rows", choices=['heldout', 'test'], default='heldout',
                        help="'heldout' (default): the reflections --holdout-reflections kept out of training. "
                             "'test': the images of a --test-fraction split.")
    parser.add_argument("--mixture", action='store_true',
                        help="Score under the full Monte Carlo mixture instead of the plugin distribution "
                             "(the same family about the mean prediction, as Ev11's held-out score uses).")
    parser.add_argument("--bins", type=int, default=20, help="Histogram bins in the plots. Default 20.")
    parser.add_argument("--out", default=None, help="Output directory. Default TARGET/calibration (or next to the checkpoint).")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the Monte Carlo samples. Default 0.")
    parser.add_argument("--gpu-id", type=int, default=0, help="The GPU to use. Ignored without one.")
    parser.add_argument("--device", default=None, help="A PyTorch device, e.g. 'cpu' or 'cuda:1'. Overrides --gpu-id.")
    parser.add_argument("--precision", default="auto", choices=["auto", "float32", "bfloat16"],
                        help="Precision of the scale model's networks. Default 'auto', as in training.")
    a = parser.parse_args(args)

    import torch
    import pandas as pd
    from abismal.device import select_device, configure, resolve_precision
    from abismal.io.manager import DataManager
    from abismal.saving import load_args, load_model

    checkpoints = find_checkpoints(a.target, a.epochs)
    out = a.out or os.path.join(a.target if os.path.isdir(a.target) else os.path.dirname(a.target) or '.', 'calibration')
    os.makedirs(out, exist_ok=True)
    device = select_device(a.gpu_id, a.device)
    configure(device)
    precision = resolve_precision(a.precision, device)
    summary_path = os.path.join(out, 'calibration_summary.csv')
    old = pd.read_csv(summary_path) if os.path.exists(summary_path) else None
    records = []
    for epoch, path in checkpoints:
        torch.manual_seed(a.seed)
        dm = DataManager.from_parser(load_args(path))
        dm.shuffle_buffer_size = 0
        train, test = dm.get_train_test_splits(repeat_train=False, repeat_test=False)
        stream = train if a.rows == 'heldout' else test
        if stream is None:
            raise ValueError("this run has no test split (--test-fraction); use --rows heldout")
        model = load_model(path, map_location=device).to(device)
        model.scale_model.precision = precision
        rows = run_pit(model, stream, device, rows=a.rows, mixture=a.mixture)
        tag = f"epoch_{epoch}" if epoch >= 0 else os.path.splitext(os.path.basename(path))[0]
        np.savez(os.path.join(out, f"calibration_{tag}.npz"), **rows)
        plot(rows, os.path.join(out, f"calibration_{tag}.png"),
             f"{os.path.basename(os.path.dirname(os.path.abspath(path)))} · {tag} · {a.rows} rows · "
             f"{'mixture' if a.mixture else 'plugin'} predictive", a.bins)
        for split, label, m in strata(rows):
            records.append({'epoch': epoch, 'rows': a.rows, 'predictive': 'mixture' if a.mixture else 'plugin',
                            'split': split, 'stratum': label, **summarize(rows['u'][m])})
        s = summarize(rows['u'])
        print(f"{tag}: {s['n']} {a.rows} rows  mean u {s['mean']:.3f}  middle half {s['middle50']:.3f}  "
              f"below 5% {s['below5']:.3f}  above 95% {s['above95']:.3f}   (ideal .500 .500 .050 .050)", flush=True)
    new = pd.DataFrame(records)
    if old is not None:
        key = ['epoch', 'rows', 'predictive']
        done = new[key].drop_duplicates()
        old = old.merge(done, on=key, how='left', indicator=True)
        old = old[old['_merge'] == 'left_only'].drop(columns='_merge')
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(['rows', 'predictive', 'epoch'], kind='stable').to_csv(summary_path, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
