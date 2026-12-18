"""
Per-shell statistics of the merged data: completeness, anomalous completeness and multiplicity from the reflections
the model has seen, and CC½ and CCanom½ from the online merge's half-data means when there is one. Also the resolution
at which CC½ falls to a threshold, for truncating the final output.

Overall statistics are the same calculation with every reflection in one shell (`overall_table`), so overall CC½ is
the correlation over all reflections, not an average of the shells'. Written out (`to_frame`), a table gets a 'shell'
column and the overall values as a last row labelled 'overall'; `split_overall` takes it back off.

Shells hold equal numbers of the reflections possible to dmin (equal-count in q = 1/d²), so completeness is the
fraction of each shell observed. Completeness counts Friedel pairs as one reflection, observed if either mate was;
anomalous completeness is the fraction of acentric pairs with both mates observed.
"""
import numpy as np

# The shell-table column holding each kind of CC½, for choosing which one the final output is cut on.
CCHALF_COLUMNS = {'pearson': 'cchalf', 'spearman': 'cchalf_spearman'}


def _ranks(x):
    """Ranks 0..n-1 of `x` (ties, which half means of real data almost never have, broken by position)."""
    r = np.empty(len(x))
    r[np.argsort(x, kind='stable')] = np.arange(len(x))
    return r


def spearman(x, y):
    """Spearman's rank correlation: Pearson's on the ranks, so a few extreme values cannot dominate it."""
    return np.corrcoef(_ranks(x), _ranks(y))[0, 1]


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
    and n, cchalf, cchalf_spearman, ccstar, w, ccanomhalf, n_anom if `halves` (2, reflections) half-data means are
    given. cchalf is Pearson's correlation of the halves, cchalf_spearman Spearman's; CC* and w are from Pearson's.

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
        t['cchalf_spearman'] = np.full(nbins, np.nan)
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
                t['cchalf_spearman'][k] = spearman(halves[0, rb], halves[1, rb])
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


def overall_table(rac, asu_id, seen, dmin=None, counts=None, halves=None):
    """`shell_table` with one shell holding every reflection to dmin: the overall statistics, as a dict of scalars."""
    t = shell_table(rac, asu_id, seen, nbins=1, dmin=dmin, counts=counts, halves=halves)
    return {k: v[0].item() for k, v in t.items()}


def to_frame(table, overall=None):
    """A DataFrame of a shell table, with a 'shell' column (1, 2, ...) and `overall` as a last row 'overall'."""
    import pandas as pd
    df = pd.DataFrame(table)
    df.insert(0, 'shell', [str(i + 1) for i in range(len(df))])
    if overall is not None:
        df = pd.concat([df, pd.DataFrame([{'shell': 'overall', **overall}])], ignore_index=True)
    return df


def split_overall(df):
    """(the shells, the overall row as a dict or None) of a table read back from `to_frame`'s CSV."""
    if 'shell' not in df:
        return df, None
    is_overall = df['shell'].astype(str) == 'overall'
    row = df[is_overall].drop(columns='shell')
    shells = df[~is_overall].drop(columns='shell').reset_index(drop=True)
    shells = shells.apply(lambda c: c.astype(float) if c.dtype == object else c)
    return shells, (row.iloc[0].to_dict() if len(row) else None)


def overall(table):
    """
    Completeness, anomalous completeness and multiplicity from the shells (NaN where not in the table). Use
    `overall_table` where the reflections are at hand: it also gives overall CC½.
    """
    n_obs = table['n_obs'].sum()
    out = dict(completeness=n_obs / max(table['n_possible'].sum(), 1),
               anom_completeness=np.nan, multiplicity=np.nan)
    if 'n_anom_possible' in table and table['n_anom_possible'].sum() > 0:
        out['anom_completeness'] = table['n_anom_obs'].sum() / table['n_anom_possible'].sum()
    if 'multiplicity' in table and n_obs > 0:
        out['multiplicity'] = np.nansum(table['multiplicity'] * table['n_obs']) / n_obs
    return out


def cchalf_cutoff(table, threshold, method='pearson'):
    """
    The resolution at which CC½ (`method` 'pearson' or 'spearman', see CCHALF_COLUMNS) first falls below
    `threshold`, going out from low resolution, interpolated linearly
    in q = 1/d² between the middles of the last shell above it and the first below; and why: 'cut', or, with None,
    'edge' (it never falls below it), 'lowest' (the lowest measured shell already does, so there is nothing sensible
    to cut at) or 'unmeasured' (no shell has a CC½).
    """
    cc = table.get(CCHALF_COLUMNS[method])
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


def summary(table, asu_id, cutoff_threshold=None, overall_stats=None, method='pearson'):
    """
    One line for the log: overall and outer-shell completeness, multiplicity and CC½. `overall_stats` (from
    `overall_table`) gives the overall values; without it they are summed from the shells, with no overall CC½.
    `method` is the CC½ the cutoff is found on.
    """
    o = overall(table) if overall_stats is None else overall_stats
    lo = np.nanmax(table['dmax'])
    hi = np.nanmin(table['dmin'])
    parts = [f"ASU {asu_id}, {lo:.2f}-{hi:.2f} A: completeness {100 * o['completeness']:.1f}%"]
    if np.isfinite(o.get('anom_completeness', np.nan)):
        parts.append(f"anomalous completeness {100 * o['anom_completeness']:.1f}%")
    if np.isfinite(o.get('multiplicity', np.nan)):
        parts.append(f"multiplicity {o['multiplicity']:.1f}")
    if np.isfinite(o.get('cchalf', np.nan)):
        parts.append(f"CC1/2 {o['cchalf']:.3f}")
    last = int(np.flatnonzero(np.isfinite(table['dmin']))[-1])
    outer = f"outer shell {table['dmax'][last]:.2f}-{table['dmin'][last]:.2f} A: completeness {100 * table['completeness'][last]:.1f}%"
    if 'cchalf' in table and np.isfinite(table['cchalf'][last]):
        outer += f", CC1/2 {table['cchalf'][last]:.3f}"
        if 'cchalf_spearman' in table and np.isfinite(table['cchalf_spearman'][last]):
            outer += f" (Spearman {table['cchalf_spearman'][last]:.3f})"
    parts.append(outer)
    if cutoff_threshold is not None and CCHALF_COLUMNS[method] in table:
        d, why = cchalf_cutoff(table, cutoff_threshold, method)
        text = {'cut': f"to {d:.2f} A" if d is not None else "", 'edge': "to the edge",
                'lowest': "nowhere (below it in the lowest shell)", 'unmeasured': "unmeasured"}[why]
        label = "CC1/2" if method == 'pearson' else "Spearman CC1/2"
        parts.append(f"{label} >= {cutoff_threshold:g} {text}")
    return "; ".join(parts)
