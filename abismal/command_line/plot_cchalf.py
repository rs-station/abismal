"""
Plot CC½ against resolution from an abismal run, with completeness and multiplicity beside it.

Reads the per-epoch shell tables abismal writes into its output directory (asu_<id>_epoch_<n>_cchalf.csv, or
_completeness.csv for a run with --no-online-merge, which has no CC½). The chosen epoch (by default the latest) is
drawn in colour, the epochs before it in grey; the dotted lines mark --threshold and where CC½ falls to it, the
resolution the final output is cut at with the same --final-cchalf. The same plot as the GUI's.

    abismal.plot_cchalf merge/                      # show the latest epoch
    abismal.plot_cchalf merge/ -o cchalf.png        # save it instead
    abismal.plot_cchalf merge/ --epoch 10 --no-statistics
    abismal.plot_cchalf merge/asu_0_epoch_30_cchalf.csv
    abismal.plot_cchalf merge/asu_0_final_cchalf.csv  # the final output's shells, to the CC½ cut

Overall statistics (in tables from abismal versions that write them) are given in the legend labels.
"""
import os
import re
from argparse import ArgumentParser, RawDescriptionHelpFormatter


def parse_args(argv=None):
    p = ArgumentParser(prog="abismal.plot_cchalf", description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    p.add_argument("path", help="An abismal output directory, or one shell table (.csv) from it.")
    p.add_argument("--asu-id", type=int, default=0, help="Which ASU to plot (default 0).")
    p.add_argument("--epoch", type=int, default=None,
                   help="The epoch to plot (default the latest); earlier ones are drawn faintly.")
    p.add_argument("--threshold", type=float, default=0.3,
                   help="CC½ to mark and to find the cutoff at (default 0.3, as --final-cchalf); 0 for none.")
    p.add_argument("--method", choices=["pearson", "spearman"], default="pearson",
                   help="Which CC½ to find the cutoff on, as --final-cchalf-method (default pearson).")
    p.add_argument("--no-statistics", dest="statistics", action="store_false",
                   help="CC½ alone, without the completeness and multiplicity panels.")
    p.add_argument("-o", "--output", default=None,
                   help="Save the figure here (any format matplotlib writes: .png, .pdf, .svg) instead of showing it.")
    p.add_argument("--dpi", type=int, default=150, help="Resolution of a saved raster image (default 150).")
    p.add_argument("--print", dest="print_table", action="store_true",
                   help="Also print the epoch's table to the terminal.")
    return p.parse_args(argv)


def load(path, asu_id=0):
    """{epoch: DataFrame} from a directory or a single table."""
    from abismal.merging.shell_plots import shell_table_files, read_shell_tables
    if os.path.isdir(path):
        files = shell_table_files(path, asu_id)
        if not files:
            raise SystemExit(f"No asu_{asu_id}_epoch_*_cchalf.csv or _completeness.csv in {path}")
    else:
        m = re.search(r'_epoch_(\d+)_', os.path.basename(path))
        files = {int(m.group(1)) if m else 0: path}
    tables = read_shell_tables(files)
    if not tables:
        raise SystemExit(f"Could not read any shell table from {path}")
    if not os.path.isdir(path) and not m:
        # Not an epoch's table: asu_<id>_final_cchalf.csv, or one renamed. Call it by its tag, not 'epoch 0'.
        tag = re.match(r'asu_\d+_(.+)_(?:cchalf|completeness)\.csv$', os.path.basename(path))
        tables[0].attrs['label'] = tag.group(1) if tag else os.path.splitext(os.path.basename(path))[0]
    return tables


def main(argv=None):
    args = parse_args(argv)
    tables = load(args.path, args.asu_id)
    from abismal.merging.shell_plots import shells_figure
    from abismal.merging.statistics import cchalf_cutoff, CCHALF_COLUMNS
    import numpy as np
    figure = None
    if args.output is None:
        import matplotlib.pyplot as plt
        figure = plt.figure
    try:
        fig = shells_figure(tables, threshold=args.threshold, epoch=args.epoch, statistics=args.statistics,
                            figure=figure, method=args.method)
    except ValueError as e:
        raise SystemExit(str(e))
    epoch = max(tables) if args.epoch is None else args.epoch
    t = tables[epoch]
    key = CCHALF_COLUMNS[args.method]
    if key in t and args.threshold:
        d, why = cchalf_cutoff({k: np.asarray(t[k], float) for k in ('dmax', 'dmin', key)}, args.threshold,
                               args.method)
        where = {'cut': f"{d:.2f} A" if d is not None else "", 'edge': "the edge of the data",
                 'lowest': "nowhere (below it in the lowest shell)", 'unmeasured': "unmeasured"}[why]
        from abismal.merging.shell_plots import table_name
        name = table_name(t, epoch)
        label = "CC1/2" if args.method == 'pearson' else "Spearman CC1/2"
        print(f"{name[0].upper() + name[1:]}: {label} >= {args.threshold:g} to {where}")
    if args.print_table:
        import pandas as pd
        with pd.option_context('display.width', 200, 'display.max_columns', 30):
            print(t.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        o = t.attrs.get('overall')
        if o:
            print("overall: " + ", ".join(f"{k} {v:.4g}" for k, v in o.items() if isinstance(v, (int, float))))
    if args.output is not None:
        fig.savefig(args.output, dpi=args.dpi, bbox_inches='tight')
        print(f"Wrote {args.output}")
        return
    plt.show()


if __name__ == "__main__":
    main()
