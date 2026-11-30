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
