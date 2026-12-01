"""abismal.plot_cchalf and the shell plots it shares with the GUI (abismal.merging.shell_plots)."""
import re
import numpy as np
import pandas as pd
import pytest
from abismal.command_line.plot_cchalf import main
from abismal.merging.shell_plots import shell_table_files, read_shell_tables, shells_figure


def _table(cc, anomalous=False, n=6):
    edges = np.linspace(1 / 20. ** 2, 1 / 2. ** 2, n + 1)
    d = 1 / np.sqrt(edges)
    t = dict(dmax=d[:-1], dmin=d[1:], completeness=np.linspace(1., .6, n), n_possible=np.full(n, 100),
             n_obs=np.full(n, 90), multiplicity=np.linspace(40., 10., n))
    if cc is not None:
        t['cchalf'] = cc
    if anomalous:
        t['anom_completeness'] = np.linspace(.95, .5, n)
        t['ccanomhalf'] = np.linspace(.5, 0., n)
    return pd.DataFrame(t)


def _run(tmp_path, epochs=(1, 2, 3), suffix='cchalf', anomalous=False):
    for e in epochs:
        cc = None if suffix == 'completeness' else np.linspace(.99, .1 * e, 6)
        _table(cc, anomalous).to_csv(tmp_path / f"asu_0_epoch_{e}_{suffix}.csv", index=False)
    return tmp_path


def test_finds_every_epoch_and_ignores_other_files(tmp_path):
    _run(tmp_path)
    (tmp_path / "asu_1_epoch_1_cchalf.csv").write_text("x")
    (tmp_path / "history.csv").write_text("x")
    files = shell_table_files(tmp_path, 0)
    assert sorted(files) == [1, 2, 3]
    assert sorted(shell_table_files(tmp_path, 1)) == [1]


def test_a_half_written_table_is_skipped(tmp_path):
    _run(tmp_path, epochs=(1,))
    (tmp_path / "asu_0_epoch_2_cchalf.csv").write_text("")
    assert sorted(read_shell_tables(shell_table_files(tmp_path))) == [1]


def test_saves_a_figure_and_reports_the_cutoff(tmp_path, capsys):
    _run(tmp_path, anomalous=True)
    out = tmp_path / "cc.png"
    main([str(tmp_path), "-o", str(out)])
    assert out.stat().st_size > 1000
    assert "Epoch 3: CC1/2 >= 0.3 to the edge of the data" in capsys.readouterr().out   # 0.99 -> 0.3
    main([str(tmp_path), "--epoch", "1", "-o", str(out)])
    assert re.search(r"Epoch 1: CC1/2 >= 0.3 to \d\.\d\d A", capsys.readouterr().out)      # 0.99 -> 0.1


def test_three_panels_with_statistics_one_without(tmp_path):
    tables = read_shell_tables(shell_table_files(_run(tmp_path)))
    assert len(shells_figure(tables).axes) == 3
    assert len(shells_figure(tables, statistics=False).axes) == 1


def test_an_earlier_epoch_draws_only_the_ones_before_it(tmp_path):
    tables = read_shell_tables(shell_table_files(_run(tmp_path)))
    ax = shells_figure(tables, epoch=2, statistics=False).axes[0]
    labels = [l.get_label() for l in ax.get_lines()]
    assert 'CC½, epoch 2' in labels
    grey = [l for l in ax.get_lines() if l.get_color() == '0.75']
    assert len(grey) == 1


def test_a_single_csv_works(tmp_path, capsys):
    _run(tmp_path, epochs=(7,))
    main([str(tmp_path / "asu_0_epoch_7_cchalf.csv"), "-o", str(tmp_path / "one.png"), "--print"])
    text = capsys.readouterr().out
    assert "Epoch 7" in text and "cchalf" in text


def test_without_the_online_merge_only_completeness_is_drawn(tmp_path):
    tables = read_shell_tables(shell_table_files(_run(tmp_path, suffix='completeness')))
    fig = shells_figure(tables)
    assert [a.get_title() for a in fig.axes] == ['Completeness, epoch 3', 'Multiplicity, epoch 3']
    with pytest.raises(ValueError):
        shells_figure(tables, statistics=False)


def test_a_missing_epoch_or_directory_is_a_clear_error(tmp_path):
    _run(tmp_path)
    with pytest.raises(SystemExit, match="no table for epoch 9"):
        main([str(tmp_path), "--epoch", "9", "-o", str(tmp_path / "x.png")])
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="No asu_0_epoch"):
        main([str(tmp_path / "empty"), "-o", str(tmp_path / "x.png")])
