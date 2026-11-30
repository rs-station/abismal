"""
Per-shell statistics of the merged data: completeness, anomalous completeness and multiplicity from the reflections
the model has seen, and CC½ and CCanom½ from the online merge's half-data means when there is one. Also the resolution
at which CC½ falls to a threshold, for truncating the final output.

Shells hold equal numbers of the reflections possible to dmin (equal-count in q = 1/d²), so completeness is the
fraction of each shell observed. Completeness counts Friedel pairs as one reflection, observed if either mate was;
anomalous completeness is the fraction of acentric pairs with both mates observed.
"""
import numpy as np


def _numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)


def friedel_mates(rac, asu_id, idx):
    """The index of each reflection's Friedel mate in the ASU (itself for centrics and non-anomalous ASUs)."""
    if not getattr(rac.reciprocal_asus[asu_id], 'anomalous', False):
        return np.asarray(idx)
    import torch    # here, so the GUI can read tables with this module without importing torch
    dev = rac.Hunique.device
    ids = rac._miller_ids(torch.full((len(idx), 1), asu_id, device=dev),
                          -rac.Hunique[torch.as_tensor(idx, device=dev)])
    return ids.reshape(-1).cpu().numpy()


def shell_table(rac, asu_id, seen, nbins=20, dmin=None, counts=None, halves=None):
    """
    A dict of per-shell arrays for one ASU: dmax, dmin, n_possible, n_obs, completeness, and, for anomalous data,
    n_anom_possible, n_anom_obs, anom_completeness; multiplicity if `counts` (observations per reflection) is given;
    and n, cchalf, ccstar, w, ccanomhalf, n_anom if `halves` (2, reflections) half-data means are given.

    `seen` is a boolean per reflection of the whole collection. Reflections past `dmin` are left out: the ASU may
    extend beyond it for the reindexing operators.
    """
    d = _numpy(rac.dHKL).astype(float)
    sel = _numpy(rac.asu_id) == asu_id
    if dmin is not None:
        sel &= d >= dmin * (1. - 1e-6)
    idx = np.flatnonzero(sel)
    q = 1. / d ** 2
    seen = _numpy(seen).astype(bool)
    mate = np.arange(len(d))
    mate[idx] = friedel_mates(rac, asu_id, idx)
    anomalous = bool(getattr(rac.reciprocal_asus[asu_id], 'anomalous', False))

    order = idx[np.argsort(q[idx], kind='stable')]
    shell = np.full(len(d), -1)
    shell[order] = np.minimum(np.arange(len(order)) * nbins // max(len(order), 1), nbins - 1)

    t = {k: np.full(nbins, np.nan) for k in ('dmax', 'dmin', 'completeness')}
    t['n_possible'] = np.zeros(nbins, dtype=int)
    t['n_obs'] = np.zeros(nbins, dtype=int)
    if anomalous:
        t['n_anom_possible'] = np.zeros(nbins, dtype=int)
        t['n_anom_obs'] = np.zeros(nbins, dtype=int)
        t['anom_completeness'] = np.full(nbins, np.nan)
    if counts is not None:
        counts = _numpy(counts).astype(float)
        t['multiplicity'] = np.full(nbins, np.nan)
    if halves is not None:
        halves = _numpy(halves)
        both = np.isfinite(halves).all(0)
        t['n'] = np.zeros(nbins, dtype=int)
        t['cchalf'] = np.full(nbins, np.nan)
        t['n_anom'] = np.zeros(nbins, dtype=int)
        t['ccanomhalf'] = np.full(nbins, np.nan)

    for k in range(nbins):
        r = np.flatnonzero(shell == k)
        if len(r) == 0:
            continue
        t['dmax'][k] = 1. / np.sqrt(q[r].min())
        t['dmin'][k] = 1. / np.sqrt(q[r].max())
        m = mate[r]
        one = (m >= r) | (m < 0)                       # each Friedel pair once
        obs = seen[r] | np.where(m >= 0, seen[np.maximum(m, 0)], False)
        t['n_possible'][k] = one.sum()
        t['n_obs'][k] = (one & obs).sum()
        t['completeness'][k] = t['n_obs'][k] / max(t['n_possible'][k], 1)
        if anomalous:
            pair = (m > r)                             # acentric pairs, once
            t['n_anom_possible'][k] = pair.sum()
            t['n_anom_obs'][k] = (pair & seen[r] & seen[np.maximum(m, 0)]).sum()
            if pair.any():
                t['anom_completeness'][k] = t['n_anom_obs'][k] / pair.sum()
        if counts is not None and t['n_obs'][k] > 0:
            t['multiplicity'][k] = counts[r].sum() / t['n_obs'][k]
        if halves is not None:
            rb = r[both[r]]
            t['n'][k] = len(rb)
            if len(rb) > 2:
                t['cchalf'][k] = np.corrcoef(halves[0, rb], halves[1, rb])[0, 1]
            if anomalous:
                mb = m[both[r]]
                keep = (mb > rb) & (mb >= 0)
                keep[keep] &= both[mb[keep]]
                rp, mp = rb[keep], mb[keep]
                t['n_anom'][k] = len(rp)
                if len(rp) > 2:
                    t['ccanomhalf'][k] = np.corrcoef(halves[0, rp] - halves[0, mp], halves[1, rp] - halves[1, mp])[0, 1]

    if halves is not None:
        ccc = np.clip(t['cchalf'], 0., 1.)
        t['w'] = 2. * ccc / (1. + ccc)
        t['ccstar'] = np.sqrt(t['w'])
    return t


def overall(table):
    """Completeness, anomalous completeness and multiplicity over all shells (NaN where not in the table)."""
    n_obs = table['n_obs'].sum()
    out = dict(completeness=n_obs / max(table['n_possible'].sum(), 1),
               anom_completeness=np.nan, multiplicity=np.nan)
    if 'n_anom_possible' in table and table['n_anom_possible'].sum() > 0:
        out['anom_completeness'] = table['n_anom_obs'].sum() / table['n_anom_possible'].sum()
    if 'multiplicity' in table and n_obs > 0:
        out['multiplicity'] = np.nansum(table['multiplicity'] * table['n_obs']) / n_obs
    return out


def cchalf_cutoff(table, threshold):
    """
    The resolution at which CC½ first falls below `threshold`, going out from low resolution, interpolated linearly
    in q = 1/d² between the middles of the last shell above it and the first below; and why: 'cut', or, with None,
    'edge' (it never falls below it), 'lowest' (the lowest measured shell already does, so there is nothing sensible
    to cut at) or 'unmeasured' (no shell has a CC½).
    """
    cc = table.get('cchalf')
    if cc is None or not np.isfinite(cc).any():
        return None, 'unmeasured'
    qc = 0.5 * (1. / table['dmax'] ** 2 + 1. / table['dmin'] ** 2)
    prev = None
    for k in range(len(cc)):
        if not np.isfinite(cc[k]):
            continue
        if cc[k] < threshold:
            if prev is None:
                return None, 'lowest'
            q0, c0 = qc[prev], cc[prev]
            q1, c1 = qc[k], cc[k]
            qstar = q0 + (c0 - threshold) * (q1 - q0) / (c0 - c1)
            return float(1. / np.sqrt(qstar)), 'cut'
        prev = k
    return None, 'edge'


def summary(table, asu_id, cutoff_threshold=None):
    """One line for the log: overall and outer-shell completeness, multiplicity and CC½."""
    o = overall(table)
    lo = np.nanmax(table['dmax'])
    hi = np.nanmin(table['dmin'])
    parts = [f"ASU {asu_id}, {lo:.2f}-{hi:.2f} A: completeness {100 * o['completeness']:.1f}%"]
    if np.isfinite(o['anom_completeness']):
        parts.append(f"anomalous completeness {100 * o['anom_completeness']:.1f}%")
    if np.isfinite(o['multiplicity']):
        parts.append(f"multiplicity {o['multiplicity']:.1f}")
    last = int(np.flatnonzero(np.isfinite(table['dmin']))[-1])
    outer = f"outer shell {table['dmax'][last]:.2f}-{table['dmin'][last]:.2f} A: completeness {100 * table['completeness'][last]:.1f}%"
    if 'cchalf' in table and np.isfinite(table['cchalf'][last]):
        outer += f", CC1/2 {table['cchalf'][last]:.3f}"
    parts.append(outer)
    if cutoff_threshold is not None and 'cchalf' in table:
        d, why = cchalf_cutoff(table, cutoff_threshold)
        text = {'cut': f"to {d:.2f} A" if d is not None else "", 'edge': "to the edge",
                'lowest': "nowhere (below it in the lowest shell)", 'unmeasured': "unmeasured"}[why]
        parts.append(f"CC1/2 >= {cutoff_threshold:g} {text}")
    return "; ".join(parts)
