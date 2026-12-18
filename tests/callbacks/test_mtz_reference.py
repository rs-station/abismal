"""MtzSaver's choice of reindexing operator against --reference-mtz."""
import gemmi
import numpy as np
import pytest
import reciprocalspaceship as rs
from types import SimpleNamespace
from abismal.callbacks.mtz import MtzSaver
from abismal.symmetry import Op


def _merged(cell, rng, n=400):
    """F/SIGF on a P 4 cell (a twinned setting, so 'k,h,-l' is a distinct operator)."""
    sg = gemmi.SpaceGroup('P 4')
    H = rng.integers(-12, 13, size=(4 * n, 3))
    ds = rs.DataSet({'H': H[:, 0], 'K': H[:, 1], 'L': H[:, 2]}, cell=gemmi.UnitCell(*cell), spacegroup=sg)
    ds = ds.infer_mtz_dtypes().set_index(['H', 'K', 'L'])
    ds = ds[~ds.index.duplicated()].hkl_to_asu()
    ds = ds[~ds.index.duplicated()].iloc[:n].copy()
    ds['F'] = rs.DataSeries(rng.gamma(2., 1., len(ds)), index=ds.index, dtype='SFAmplitude')
    ds['SIGF'] = rs.DataSeries(np.full(len(ds), 0.1), index=ds.index, dtype='Stddev')
    return ds


def _saver(reference, ops=('x,y,z', 'y,x,-z')):
    saver = MtzSaver.__new__(MtzSaver)
    saver.reference_mtz = reference
    saver.model = SimpleNamespace(reindexing_ops=[Op(op) for op in ops])
    return saver


@pytest.mark.parametrize('stretch', [1.0, 1.01, 1.03])
def test_a_reference_with_a_slightly_different_cell_still_picks_the_operator(stretch):
    rng = np.random.default_rng(0)
    cell = (60., 60., 90., 90., 90., 90.)
    merged = _merged(cell, rng)
    # The reference is the data in the other indexing setting, on a cell a few percent off.
    reference = merged.apply_symop(gemmi.Op('k,h,-l')).hkl_to_asu()
    reference.cell = gemmi.UnitCell(60. * stretch, 60. * stretch, 90. * stretch, 90., 90., 90.)
    out = _saver(reference).reindex_dataset(merged.copy(), anomalous=False)
    joined = out[['F']].join(reference[['F']].rename(columns={'F': 'Fref'}), check_isomorphous=False).dropna()
    assert len(joined) > 100
    np.testing.assert_allclose(joined['F'].to_numpy(float), joined['Fref'].to_numpy(float))


def test_a_reference_sharing_no_reflections_leaves_the_data_as_it_is():
    rng = np.random.default_rng(1)
    merged = _merged((60., 60., 90., 90., 90., 90.), rng)
    reference = merged.iloc[:0].copy()
    out = _saver(reference).reindex_dataset(merged.copy(), anomalous=False)
    assert out.index.equals(merged.index)


def _trained_saver(tmp_path, *flags, final_cchalf=0.3):
    import torch
    from abismal import tracking
    from model_helpers import build_cli_model, synthetic_batch
    model, args = build_cli_model(*flags)
    batch = synthetic_batch(model, num_images=6, refls_per_image=40).map(torch.as_tensor)
    model.train()
    for _ in range(3):
        with tracking.track():
            model(batch, training=True)
    saver = MtzSaver(str(tmp_path), dmin=4., final_cchalf=final_cchalf)
    saver.model = model
    return saver


def test_each_epoch_writes_completeness_and_logs_it(tmp_path, caplog):
    import logging
    import pandas as pd
    saver = _trained_saver(tmp_path)
    with caplog.at_level(logging.INFO, logger='abismal.callbacks.mtz'):
        saver.on_epoch_end(0)
    t = pd.read_csv(tmp_path / 'asu_0_epoch_1_cchalf.csv')
    for k in ('completeness', 'n_possible', 'n_obs', 'multiplicity', 'cchalf'):
        assert k in t.columns
    assert 0 < t['completeness'].max() <= 1
    assert 'Epoch 1, ASU 0' in caplog.text and 'completeness' in caplog.text
    assert t['shell'].iloc[-1] == 'overall'
    assert 'CC1/2' in caplog.text.split('outer shell')[0]          # the overall CC1/2, before the outer shell


def test_without_the_online_merge_completeness_is_still_written(tmp_path):
    saver = _trained_saver(tmp_path, "--no-online-merge")
    saver.on_epoch_end(0)
    assert (tmp_path / 'asu_0_epoch_1_completeness.csv').exists()
    saver.on_train_end()
    assert (tmp_path / 'asu_0_final.mtz').exists()        # written, but not cut


def test_the_final_output_is_cut_where_cchalf_falls(tmp_path, monkeypatch):
    saver = _trained_saver(tmp_path)
    saver.on_epoch_end(0)
    monkeypatch.setattr(MtzSaver, 'final_dmin', lambda self, asu_id: (5., 'cut at 5.00 A'))
    saver.on_train_end()
    final = rs.read_mtz(str(tmp_path / 'asu_0_final.mtz'))
    epoch = rs.read_mtz(str(tmp_path / 'asu_0_epoch_1.mtz'))
    assert final.compute_dHKL()['dHKL'].min() >= 5.
    assert epoch.compute_dHKL()['dHKL'].min() < 5.
    # The final output's statistics, shells and overall, to the cut.
    from abismal.merging.statistics import split_overall
    import pandas as pd
    shells, o = split_overall(pd.read_csv(tmp_path / 'asu_0_final_cchalf.csv'))
    assert shells['dmin'].min() >= 5. - 1e-3 and o is not None
    assert o['n_possible'] == shells['n_possible'].sum()


def test_final_dmin_reads_the_cchalf_table(tmp_path, monkeypatch):
    saver = _trained_saver(tmp_path)
    table = dict(dmax=np.array([20., 6., 5.]), dmin=np.array([6., 5., 4.]), cchalf=np.array([0.9, 0.5, 0.1]))
    monkeypatch.setattr(MtzSaver, 'shell_table', lambda self, asu_id: table)
    d, why = saver.final_dmin(0)
    assert 4. < d < 6. and 'cut at' in why
    table['cchalf'] = np.array([0.2, 0.1, 0.0])
    assert saver.final_dmin(0)[0] is None
    table['cchalf'] = np.array([0.9, 0.8, 0.7])
    assert saver.final_dmin(0)[0] is None


def test_final_cchalf_zero_writes_no_final_output(tmp_path):
    saver = _trained_saver(tmp_path, final_cchalf=0.)
    saver.on_train_end()
    assert not (tmp_path / 'asu_0_final.mtz').exists()
