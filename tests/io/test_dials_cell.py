"""StillsLoader's unit cell estimate: a seeded random sample of .expt files, stopped at a relative standard error."""
import numpy as np
import pytest

from abismal.io.dials import StillsLoader, CELL_REL_SE


def _fake_run(monkeypatch, n_files, crystals_per_file=1, drift=0.002, scatter=0.0015, seed=1):
    """
    n_files synthetic .expt files whose a and b drift linearly by `drift` (relative) over the run, with per-crystal
    scatter, like cxidb 81 (a fell 0.18% over the run; crystals scatter 0.13%). Returns the files, the true mean cell
    over all crystals, and the list of files read.
    """
    rng = np.random.default_rng(seed)
    base = np.array([93.2, 93.2, 130.8, 90., 90., 120.])
    cells = {}
    for i in range(n_files):
        c = np.tile(base, (crystals_per_file, 1))
        c[:, :2] *= 1 - drift * i / max(n_files - 1, 1)
        c[:, :3] *= 1 + scatter * rng.standard_normal((crystals_per_file, 1))
        cells[f"run_{i:06d}.expt"] = c
    read = []

    def crystal_cells(f):
        read.append(f)
        return cells[f]
    monkeypatch.setattr(StillsLoader, "_crystal_cells", staticmethod(crystal_cells))
    truth = np.concatenate(list(cells.values())).mean(0)
    return list(cells), truth, read


def test_many_small_files_stop_early_and_unbiased(monkeypatch):
    files, truth, read = _fake_run(monkeypatch, 100_000)
    cell = np.array(StillsLoader.get_average_cell(files).parameters)
    assert len(read) < 2_000                      # a few hundred at 0.15% scatter, not 100k
    # Within 4 standard errors of the full mean, although the run drifts 0.2%: the files are sampled at random.
    assert np.all(np.abs(cell - truth) <= 4 * CELL_REL_SE * truth)
    # Reading the first files instead would be off by about half the drift.
    first = np.concatenate([StillsLoader._crystal_cells(f) for f in files[:len(read)]]).mean(0)
    assert np.abs(first[0] - truth[0]) > 5 * CELL_REL_SE * truth[0]


def test_a_few_files_are_all_read_and_give_the_exact_mean(monkeypatch):
    files, truth, read = _fake_run(monkeypatch, 7, crystals_per_file=50)
    cell = np.array(StillsLoader.get_average_cell(files).parameters)
    assert sorted(read) == sorted(files)
    np.testing.assert_allclose(cell, truth, rtol=1e-12)


def test_the_estimate_is_reproducible(monkeypatch):
    files, _, read = _fake_run(monkeypatch, 5_000)
    first = StillsLoader.get_average_cell(files).parameters
    order = list(read)
    read.clear()
    assert StillsLoader.get_average_cell(files).parameters == first
    assert read == order


def test_files_without_crystals_are_refused(monkeypatch):
    monkeypatch.setattr(StillsLoader, "_crystal_cells", staticmethod(lambda f: np.zeros((0, 6))))
    with pytest.raises(ValueError, match="no crystals"):
        StillsLoader.get_average_cell(["a.expt", "b.expt"])


def test_a_real_file(stills_expt, stills_refl):
    pytest.importorskip("dxtbx")
    loader = StillsLoader([stills_expt], [stills_refl])
    exact = StillsLoader._crystal_cells(stills_expt).mean(0)
    np.testing.assert_allclose(loader.cell.parameters, exact, rtol=1e-12)
    assert loader.spacegroup is not None
