"""Completeness, multiplicity and the CC½ cutoff (abismal.merging.statistics)."""
import numpy as np
import torch
from abismal.merging.statistics import (shell_table, overall, overall_table, to_frame, split_overall, cchalf_cutoff,
                                       friedel_mates, summary)
from model_helpers import build_small_model


def _rac(**kw):
    return build_small_model(**kw).surrogate_posterior.rac


def test_everything_seen_is_complete():
    rac = _rac()
    t = shell_table(rac, 0, torch.ones(rac.asu_size, dtype=torch.bool), nbins=5,
                    counts=torch.full((rac.asu_size,), 3.))
    np.testing.assert_allclose(t['completeness'], 1.)
    np.testing.assert_allclose(t['anom_completeness'], 1.)
    # 3 per Friedel mate: 6 per acentric pair, 3 per centric.
    assert np.all((t['multiplicity'] > 3.) & (t['multiplicity'] <= 6.))
    assert np.all(np.diff(t['dmin']) < 0)                 # low resolution first
    assert abs(t['n_possible'].sum() - t['n_possible'].mean() * 5) < 1e-9


def test_one_mate_of_each_pair_is_complete_but_not_anomalously():
    rac = _rac()
    idx = np.arange(rac.asu_size)
    mate = friedel_mates(rac, 0, idx)
    assert np.all(mate >= 0) and np.array_equal(mate[mate], idx)
    seen = torch.as_tensor(mate >= idx)                   # one of each pair, and every centric
    t = shell_table(rac, 0, seen, nbins=4)
    np.testing.assert_allclose(t['completeness'], 1.)
    np.testing.assert_allclose(t['anom_completeness'], 0.)
    o = overall(t)
    assert o['completeness'] == 1. and o['anom_completeness'] == 0.


def test_unanomalous_asu_counts_each_reflection_once():
    import gemmi
    from abismal.symmetry import ReciprocalASU, ReciprocalASUCollection
    rac = ReciprocalASUCollection(ReciprocalASU(gemmi.UnitCell(34., 45., 98., 90., 90., 90.),
                                           gemmi.SpaceGroup("P 21 21 21"), 4., anomalous=False))
    seen = torch.zeros(rac.asu_size, dtype=torch.bool)
    seen[::2] = True
    t = shell_table(rac, 0, seen, nbins=3)
    assert 'anom_completeness' not in t
    assert t['n_possible'].sum() == rac.asu_size
    assert abs(overall(t)['completeness'] - 0.5) < 0.01


def test_reflections_past_dmin_are_left_out():
    rac = _rac()
    d = rac.dHKL.numpy()
    t = shell_table(rac, 0, torch.ones(rac.asu_size, dtype=torch.bool), nbins=3, dmin=6.)
    assert np.nanmin(t['dmin']) >= 6. - 1e-4
    full = shell_table(rac, 0, torch.ones(rac.asu_size, dtype=torch.bool), nbins=3)
    assert t['n_possible'].sum() < full['n_possible'].sum()
    assert (d >= 6.).sum() >= t['n_possible'].sum()


def _table(cc, d_edges):
    d_edges = np.asarray(d_edges, float)
    return dict(dmax=d_edges[:-1], dmin=d_edges[1:], cchalf=np.asarray(cc, float))


def test_cutoff_interpolates_between_shell_middles():
    t = _table([0.99, 0.9, 0.5, 0.1], [20., 4., 3., 2.5, 2.])
    q = 0.5 * (1 / t['dmax'] ** 2 + 1 / t['dmin'] ** 2)
    expected = 1 / np.sqrt(q[2] + (0.5 - 0.3) * (q[3] - q[2]) / (0.5 - 0.1))
    d, why = cchalf_cutoff(t, 0.3)
    assert why == 'cut'
    np.testing.assert_allclose(d, expected)
    assert t['dmin'][3] < d < t['dmax'][2]


def test_cutoff_is_none_when_never_crossed_or_crossed_at_once():
    assert cchalf_cutoff(_table([0.99, 0.8, 0.5], [10., 4., 3., 2.]), 0.3) == (None, 'edge')
    assert cchalf_cutoff(_table([0.2, 0.1, 0.0], [10., 4., 3., 2.]), 0.3) == (None, 'lowest')
    assert cchalf_cutoff(_table([np.nan] * 3, [10., 4., 3., 2.]), 0.3) == (None, 'unmeasured')
    # Unmeasured shells are skipped.
    assert cchalf_cutoff(_table([0.9, np.nan, 0.1], [10., 4., 3., 2.]), 0.3)[0] is not None


def test_summary_mentions_completeness_and_cutoff():
    rac = _rac()
    t = shell_table(rac, 0, torch.ones(rac.asu_size, dtype=torch.bool), nbins=3,
                    halves=np.stack([np.arange(rac.asu_size, dtype=float)] * 2))
    line = summary(t, 0, 0.3)
    assert 'completeness 100.0%' in line and 'anomalous completeness 100.0%' in line and 'CC1/2' in line


def test_overall_cchalf_is_the_correlation_over_every_reflection():
    rac = _rac()
    rng = np.random.default_rng(0)
    truth = rng.gamma(1., 1., rac.asu_size)
    halves = truth + rng.normal(0., 0.5, (2, rac.asu_size))
    seen = torch.ones(rac.asu_size, dtype=torch.bool)
    counts = torch.full((rac.asu_size,), 2.)
    o = overall_table(rac, 0, seen, counts=counts, halves=halves)
    assert abs(o['cchalf'] - np.corrcoef(halves[0], halves[1])[0, 1]) < 1e-12
    assert o['completeness'] == 1. and o['n_possible'] == shell_table(rac, 0, seen, nbins=5)['n_possible'].sum()
    shells = shell_table(rac, 0, seen, nbins=5, counts=counts, halves=halves)
    assert abs(o['multiplicity'] - overall(shells)['multiplicity']) < 1e-9
    assert f"CC1/2 {o['cchalf']:.3f}" in summary(shells, 0, overall_stats=o)


def test_the_overall_row_round_trips_through_csv(tmp_path):
    import pandas as pd
    rac = _rac()
    seen = torch.ones(rac.asu_size, dtype=torch.bool)
    halves = np.random.default_rng(1).normal(size=(2, rac.asu_size))
    t = shell_table(rac, 0, seen, nbins=4, halves=halves)
    o = overall_table(rac, 0, seen, halves=halves)
    to_frame(t, o).to_csv(tmp_path / "t.csv", index=False)
    shells, back = split_overall(pd.read_csv(tmp_path / "t.csv"))
    assert len(shells) == 4 and shells['cchalf'].dtype == float and 'shell' not in shells
    np.testing.assert_allclose(shells['cchalf'], t['cchalf'])
    assert abs(back['cchalf'] - o['cchalf']) < 1e-12
    # Tables written before the overall row read as before.
    pd.DataFrame(t).to_csv(tmp_path / "old.csv", index=False)
    old, none = split_overall(pd.read_csv(tmp_path / "old.csv"))
    assert none is None and len(old) == 4
