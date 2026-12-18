"""Spearman's CC½ beside Pearson's in the shell tables, and --final-cchalf-method choosing which one the cut uses."""
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import spearmanr
from abismal.merging.statistics import shell_table, overall_table, cchalf_cutoff, spearman, summary
from model_helpers import build_small_model


def _rac():
    return build_small_model().surrogate_posterior.rac


def test_spearman_matches_scipy():
    rng = np.random.default_rng(1)
    x = rng.gamma(1., 1., 500)
    y = x + rng.normal(0., 1., 500)
    assert abs(spearman(x, y) - spearmanr(x, y)[0]) < 1e-12


def test_shells_hold_both_correlations():
    rac = _rac()
    rng = np.random.default_rng(0)
    truth = rng.gamma(1., 1., rac.asu_size)
    halves = truth + rng.normal(0., 0.5, (2, rac.asu_size))
    seen = torch.ones(rac.asu_size, dtype=torch.bool)
    t = shell_table(rac, 0, seen, nbins=3, halves=halves)
    o = overall_table(rac, 0, seen, halves=halves)
    assert np.isfinite(t['cchalf_spearman']).all()
    assert abs(o['cchalf_spearman'] - spearmanr(halves[0], halves[1])[0]) < 1e-12


def test_one_shared_outlier_moves_pearson_but_not_spearman():
    """The case for Spearman: a single reflection far out in both halves makes Pearson's CC½ look like signal."""
    rac = _rac()
    rng = np.random.default_rng(2)
    halves = rng.normal(0., 1., (2, rac.asu_size))           # no signal at all
    halves[:, 0] = 1e3
    seen = torch.ones(rac.asu_size, dtype=torch.bool)
    o = overall_table(rac, 0, seen, halves=halves)
    assert o['cchalf'] > 0.9 and abs(o['cchalf_spearman']) < 0.2


def _table(pearson, spearman_cc):
    d = np.array([20., 4., 3., 2.5, 2.])
    return dict(dmax=d[:-1], dmin=d[1:], cchalf=np.asarray(pearson, float),
                cchalf_spearman=np.asarray(spearman_cc, float))


def test_the_cutoff_uses_the_chosen_correlation():
    t = _table([0.99, 0.9, 0.6, 0.5], [0.99, 0.8, 0.2, 0.1])
    assert cchalf_cutoff(t, 0.3) == (None, 'edge')
    d, why = cchalf_cutoff(t, 0.3, 'spearman')
    assert why == 'cut' and t['dmin'][2] < d < t['dmax'][1]
    full = dict(t, completeness=np.ones(4), n_obs=np.full(4, 10), n_possible=np.full(4, 10))
    assert 'Spearman CC1/2 >= 0.3' in summary(full, 0, 0.3, method='spearman')


def test_the_saver_cuts_on_the_chosen_correlation(tmp_path, monkeypatch):
    from abismal.callbacks.mtz import MtzSaver
    t = _table([0.99, 0.9, 0.6, 0.5], [0.99, 0.8, 0.2, 0.1])
    monkeypatch.setattr(MtzSaver, 'shell_table', lambda self, asu_id: t)
    saver = MtzSaver(str(tmp_path), dmin=2., final_cchalf=0.3)
    saver.model = type('M', (), {'surrogate_posterior': type('S', (), {'online_merge': object()})()})()
    assert saver.final_dmin(0)[0] is None
    saver.final_cchalf_method = 'spearman'
    d, why = saver.final_dmin(0)
    assert d is not None and 'Spearman' in why


def test_the_flag_parses():
    from abismal.command_line.parser import parser
    assert parser.parse_args(["x.stream", "-d", "2"]).final_cchalf_method == 'pearson'
    assert parser.parse_args(["x.stream", "-d", "2", "--final-cchalf-method", "spearman"]).final_cchalf_method \
        == 'spearman'
    with pytest.raises(SystemExit):
        parser.parse_args(["x.stream", "-d", "2", "--final-cchalf-method", "kendall"])


def test_plot_cchalf_reports_the_chosen_cutoff(tmp_path, capsys):
    from abismal.command_line.plot_cchalf import main
    t = _table([0.99, 0.9, 0.6, 0.5], [0.99, 0.8, 0.2, 0.1])
    pd.DataFrame(dict(t, completeness=np.ones(4), n_possible=np.full(4, 10), n_obs=np.full(4, 10))).to_csv(
        tmp_path / "asu_0_epoch_1_cchalf.csv", index=False)
    main([str(tmp_path), "-o", str(tmp_path / "a.png"), "--method", "spearman"])
    out = capsys.readouterr().out
    assert "Spearman CC1/2 >= 0.3 to" in out and "edge" not in out
