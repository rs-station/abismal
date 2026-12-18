"""
Plots of the per-shell tables abismal writes every epoch (asu_<id>_epoch_<n>_cchalf.csv, or _completeness.csv
without the online merge): CC½ and CCanom½, completeness and multiplicity against resolution. Shared by the GUI and
`abismal.plot_cchalf`. Everything draws onto axes it is handed, so callers choose pyplot or a bare Figure.

A table's overall statistics (its CSV's last row, 'overall', in tables written since they were added) are kept in
`t.attrs['overall']` and shown in the legend labels.
"""
import glob
import os
import re

import numpy as np

_TABLE = re.compile(r'asu_(\d+)_epoch_(\d+)_(cchalf|completeness)\.csv$')

# Round resolutions to put ticks at, in Å.
_NICE_D = np.array([50, 20, 10, 8, 6, 5, 4, 3.5, 3, 2.8, 2.6, 2.5, 2.4, 2.2, 2, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.1, 1.0,
                    0.9, 0.8, 0.7])


def shell_table_files(out_dir, asu_id=0):
    """{epoch: path} of one ASU's per-epoch shell tables under an abismal output directory."""
    files = {}
    for path in glob.glob(os.path.join(str(out_dir), f"asu_{asu_id}_epoch_*_*.csv")):
        m = _TABLE.search(os.path.basename(path))
        if m and int(m.group(1)) == asu_id:
            files[int(m.group(2))] = path
    return files


def read_shell_tables(files):
    """
    {epoch: DataFrame} of the shells from {epoch: path}, skipping any that cannot be read yet (still being written).
    The overall row, if the table has one, goes to `t.attrs['overall']` (a dict).
    """
    import pandas as pd
    from abismal.merging.statistics import split_overall
    tables = {}
    for epoch, path in files.items():
        try:
            t, overall = split_overall(pd.read_csv(path))
        except Exception:
            continue
        if {'dmax', 'dmin'} <= set(t.columns) and not t.empty:
            t.attrs['overall'] = overall
            tables[epoch] = t
    return tables


def overall_stat(t, key):
    """One overall statistic of a table read by `read_shell_tables`, or None if it has none."""
    o = getattr(t, 'attrs', {}).get('overall') or {}
    v = o.get(key)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def table_name(t, epoch):
    """What to call a table in labels: `t.attrs['label']` if set (e.g. 'final'), else 'epoch N'."""
    return getattr(t, 'attrs', {}).get('label') or f'epoch {epoch}'


def _with_overall(label, value, fmt):
    return label if value is None else f"{label} (overall {fmt.format(value)})"


def q_mid(t):
    """The middle of each shell in q = 1/d²."""
    return 0.5 * (1. / np.asarray(t['dmax'], float) ** 2 + 1. / np.asarray(t['dmin'], float) ** 2)


def resolution_axis(ax, t):
    """
    Label an x axis in q = 1/d² with resolutions in Å, at round values that do not crowd each other, over the
    shells' full range (their edges, not their middles, so dmin itself gets a tick).
    """
    from matplotlib.ticker import FuncFormatter
    qlo = 1. / np.nanmax(np.asarray(t['dmax'], float)) ** 2
    qhi = 1. / np.nanmin(np.asarray(t['dmin'], float)) ** 2
    ticks = 1. / _NICE_D ** 2
    ticks = ticks[(ticks >= qlo * (1 - 1e-3)) & (ticks <= qhi * (1 + 1e-3))]   # dmin is 2.5001, not 2.5
    kept = []
    for x in ticks[::-1]:                 # from dmin out, dropping any closer than 8% of the axis to the last kept
        if not kept or kept[-1] - x > 0.08 * (qhi - qlo):
            kept.append(x)
    if len(kept) >= 2:
        ax.set_xticks(sorted(kept))
    pad = 0.02 * (qhi - qlo)
    ax.set_xlim(qlo - pad, qhi + pad)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{1. / np.sqrt(x):.3g}' if x > 0 else ''))
    ax.set_xlabel('Resolution (Å)')
    ax.grid(which='both', axis='both', ls='-.')


def _legend(ax, outside):
    if outside:
        ax.legend(fontsize='small', framealpha=0.85, loc='upper left', bbox_to_anchor=(1, 1))
    else:
        ax.legend(fontsize='small', framealpha=0.85)


def draw_cchalf(ax, tables, threshold=0.3, epoch=None, legend_outside=True, method='pearson'):
    """
    CC½ against resolution, {epoch: DataFrame}. `epoch` (default the latest) in colour, with CCanom½ dashed for
    anomalous data; the epochs before it as faint grey lines, to show it converging. A dotted line marks `threshold`
    (the --final-cchalf the final output is cut at), and a vertical one where CC½ (`method`, as
    --final-cchalf-method) falls to it. Spearman's CC½, where the table has it, is drawn thin beside Pearson's.
    """
    from abismal.merging.statistics import cchalf_cutoff, CCHALF_COLUMNS

    tables = {e: t for e, t in tables.items() if 'cchalf' in t}
    if not tables:
        raise ValueError("no CC1/2 in these tables (was the online merge off?)")
    epochs = sorted(tables)
    latest = epochs[-1] if epoch is None else epoch
    if latest not in tables:
        raise ValueError(f"no table for epoch {latest}; there are epochs {epochs[0]}-{epochs[-1]}")
    earlier = [e for e in epochs if e < latest]
    for i, e in enumerate(earlier):
        t = tables[e]
        ax.plot(q_mid(t), t['cchalf'], color='0.75', lw=0.8, zorder=1,
                label='CC½, earlier epochs' if i == 0 else None)
    t = tables[latest]
    q = q_mid(t)
    ax.plot(q, t['cchalf'], color='C0', lw=2, marker='o', ms=3, zorder=3,
            label=_with_overall(f'CC½, {table_name(t, latest)}', overall_stat(t, 'cchalf'), '{:.3f}'))
    if 'cchalf_spearman' in t and np.isfinite(np.asarray(t['cchalf_spearman'], float)).any():
        ax.plot(q, t['cchalf_spearman'], color='C0', lw=1, ls=':', marker='.', ms=3, zorder=3,
                label=_with_overall(f'CC½ (Spearman), {table_name(t, latest)}', overall_stat(t, 'cchalf_spearman'),
                                    '{:.3f}'))
    if 'ccanomhalf' in t and np.isfinite(np.asarray(t['ccanomhalf'], float)).any():
        ax.plot(q, t['ccanomhalf'], color='C3', lw=1.5, ls='--', marker='o', ms=3, zorder=3,
                label=_with_overall(f'CCanom½, {table_name(t, latest)}', overall_stat(t, 'ccanomhalf'), '{:.3f}'))
    key = CCHALF_COLUMNS[method]
    if threshold and key in t:
        label = 'CC½' if method == 'pearson' else 'Spearman CC½'
        ax.axhline(threshold, color='0.4', ls=':', lw=1, label=f'{label} = {threshold:g}')
        d, _ = cchalf_cutoff({k: np.asarray(t[k], float) for k in ('dmax', 'dmin', key)}, threshold, method)
        if d is not None:
            ax.axvline(1. / d ** 2, color='0.4', ls=':', lw=1)
            ax.annotate(f'{d:.2f} Å', (1. / d ** 2, 0.), xycoords=('data', 'axes fraction'), xytext=(3, 3),
                        textcoords='offset points', va='bottom', fontsize='small', color='0.3')
    resolution_axis(ax, t)
    ax.set_ylabel('CC')
    values = np.concatenate([np.asarray(t[k], float) for k in ('cchalf', 'cchalf_spearman', 'ccanomhalf') if k in t])
    lowest = np.nanmin(values) if np.isfinite(values).any() else 0.
    ax.set_ylim(min(-0.05, lowest - 0.05), 1.05)
    _legend(ax, legend_outside)
    return latest


def draw_completeness(ax, table, legend_outside=True):
    """Completeness (and anomalous completeness, for anomalous data) against resolution, in percent."""
    q = q_mid(table)
    pct = lambda v: None if v is None else 100 * v
    ax.plot(q, 100 * np.asarray(table['completeness'], float), color='C0', lw=2, marker='o', ms=3,
            label=_with_overall('Completeness', pct(overall_stat(table, 'completeness')), '{:.1f}%'))
    if 'anom_completeness' in table:
        ax.plot(q, 100 * np.asarray(table['anom_completeness'], float), color='C3', lw=1.5, ls='--', marker='o',
                ms=3, label=_with_overall('Anomalous completeness', pct(overall_stat(table, 'anom_completeness')),
                                          '{:.1f}%'))
    resolution_axis(ax, table)
    ax.set_ylabel('Completeness (%)')
    ax.set_ylim(0, 105)
    _legend(ax, legend_outside)


def draw_multiplicity(ax, table, legend_outside=True):
    """Observations per measured reflection against resolution."""
    q = q_mid(table)
    ax.plot(q, table['multiplicity'], color='C2', lw=2, marker='o', ms=3,
            label=_with_overall('Multiplicity', overall_stat(table, 'multiplicity'), '{:.1f}'))
    resolution_axis(ax, table)
    ax.set_ylabel('Multiplicity')
    ax.set_ylim(bottom=0)
    _legend(ax, legend_outside)


def shells_figure(tables, threshold=0.3, epoch=None, statistics=True, figure=None, method='pearson'):
    """
    A figure of CC½ against resolution, with completeness and multiplicity beside it if `statistics`. Panels whose
    columns the tables lack (CC½ without the online merge, multiplicity without observation counts) are left out.
    `figure(figsize=...)` makes the figure: a bare matplotlib Figure by default, `pyplot.figure` to show it.
    """
    if figure is None:
        from matplotlib.figure import Figure as figure
    epochs = sorted(tables)
    if not epochs:
        raise ValueError("no shell tables")
    epoch = epochs[-1] if epoch is None else epoch
    if epoch not in tables:
        raise ValueError(f"no table for epoch {epoch}; there are epochs {epochs[0]}-{epochs[-1]}")
    t = tables[epoch]
    panels = []
    if 'cchalf' in t:
        panels.append('cchalf')
    if statistics and 'completeness' in t:
        panels.append('completeness')
    if statistics and 'multiplicity' in t and np.isfinite(np.asarray(t['multiplicity'], float)).any():
        panels.append('multiplicity')
    if not panels:
        raise ValueError("nothing to plot in these tables")
    fig = figure(figsize=(5.2 * len(panels), 3.8))
    axes = np.atleast_1d(fig.subplots(1, len(panels)))
    for ax, panel in zip(axes, panels):
        if panel == 'cchalf':
            draw_cchalf(ax, tables, threshold, epoch, legend_outside=False, method=method)
            ax.set_title('CC½')
        elif panel == 'completeness':
            draw_completeness(ax, t, legend_outside=False)
            ax.set_title(f'Completeness, {table_name(t, epoch)}')
        else:
            draw_multiplicity(ax, t, legend_outside=False)
            ax.set_title(f'Multiplicity, {table_name(t, epoch)}')
    fig.tight_layout()
    return fig
