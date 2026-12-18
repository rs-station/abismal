"""Difference maps between the ASUs of a --separate run, phased by the TorchRef refinement of ASU 0."""
import warnings

import numpy as np
import pytest
import reciprocalspaceship as rs

from abismal.callbacks.difference_map import amplitudes, difference_map, difference_maps
from abismal.callbacks.torchref import TorchRefRunner

CELL = [30., 40., 50., 90., 90., 90.]
SG = "P 21 21 21"


def _hkl():
    return np.array([(h, k, l) for h in range(0, 4) for k in range(0, 4) for l in range(1, 5)], "int32")


def write_merged(path, f, sigf, anomalous=False):
    hkl = _hkl()
    data = {"H": hkl[:, 0], "K": hkl[:, 1], "L": hkl[:, 2]}
    if anomalous:
        data.update({"F(+)": f, "SIGF(+)": sigf, "F(-)": f, "SIGF(-)": sigf})
    else:
        data.update({"F": f, "SIGF": sigf})
    ds = rs.DataSet(data, cell=CELL, spacegroup=SG).infer_mtz_dtypes()
    if anomalous:
        ds = ds.astype({"F(+)": "FriedelSFAmplitude", "F(-)": "FriedelSFAmplitude",
                        "SIGF(+)": "StddevFriedelSF", "SIGF(-)": "StddevFriedelSF"})
    ds.set_index(["H", "K", "L"]).write_mtz(str(path))


def write_refined(path, phases):
    hkl = _hkl()
    ds = rs.DataSet({"H": hkl[:, 0], "K": hkl[:, 1], "L": hkl[:, 2], "FWT": np.ones(len(hkl)), "PHWT": phases},
                    cell=CELL, spacegroup=SG).infer_mtz_dtypes()
    ds = ds.astype({"FWT": "SFAmplitude", "PHWT": "Phase"})
    ds.set_index(["H", "K", "L"]).write_mtz(str(path))


@pytest.fixture
def run(tmp_path):
    n = len(_hkl())
    rng = np.random.default_rng(0)
    f0 = rng.uniform(10, 20, n)
    write_merged(tmp_path / "asu_0_epoch_3.mtz", f0, np.full(n, 1.))
    write_merged(tmp_path / "asu_1_epoch_3.mtz", f0 + 2., np.full(n, 1.))
    write_merged(tmp_path / "asu_2_epoch_3.mtz", f0 - 1., np.full(n, 1.))
    d = tmp_path / "torchref_0_asu_0_epoch_3"
    d.mkdir()
    write_refined(d / "refined.mtz", rng.uniform(-180, 180, n))
    return tmp_path


def test_the_map_is_on_minus_off_with_the_refined_phases(run):
    out = difference_map(run / "asu_1_epoch_3.mtz", run / "asu_0_epoch_3.mtz",
                         run / "torchref_0_asu_0_epoch_3" / "refined.mtz", run / "d.mtz")
    d = rs.read_mtz(str(out))
    assert list(d.columns) == ["DF", "SigDF", "W", "wDF", "Phi"]
    assert np.allclose(d["DF"], 2.)
    assert np.allclose(d["SigDF"], np.sqrt(2.))
    assert np.allclose(d["wDF"], d["DF"] * d["W"])
    ref = rs.read_mtz(str(run / "torchref_0_asu_0_epoch_3" / "refined.mtz"))
    assert np.allclose(d["Phi"], ref.loc[d.index, "PHWT"], atol=1e-3)


def test_anomalous_outputs_are_combined_into_one_amplitude(tmp_path):
    n = len(_hkl())
    write_merged(tmp_path / "a.mtz", np.full(n, 5.), np.full(n, 2.), anomalous=True)
    f = amplitudes(tmp_path / "a.mtz")
    assert np.allclose(f["F"], 5.)
    # Two equal-weight mates (centrics: one) halve the variance.
    assert np.all(f["SIGF"] <= 2. + 1e-6)


def test_every_pair_is_written_later_minus_earlier(run):
    written = difference_maps(str(run), "epoch_3", str(run / "torchref_0_asu_0_epoch_3" / "refined.mtz"), 3)
    names = sorted(p.split("/")[-1] for p in written)
    assert names == ["1_minus_0.mtz", "2_minus_0.mtz", "2_minus_1.mtz"]
    assert np.allclose(rs.read_mtz(str(run / "diffmaps_epoch_3" / "2_minus_1.mtz"))["DF"], -3.)
    both = difference_maps(str(run), "epoch_3", str(run / "torchref_0_asu_0_epoch_3" / "refined.mtz"), 2,
                           all_pairs=True)
    assert sorted(p.split("/")[-1] for p in both) == ["0_minus_1.mtz", "1_minus_0.mtz"]


class Done:
    returncode = 0
    def poll(self): return 0
    def wait(self): return 0


def test_a_finished_refinement_phases_the_maps_of_a_separate_run(run):
    runner = TorchRefRunner(str(run), None, num_asus=2)
    runner.processes = [(Done(), str(run / "torchref_0_asu_0_epoch_3"))]
    runner._reap()
    assert (run / "diffmaps_epoch_3" / "1_minus_0.mtz").exists()


def test_a_single_asu_run_makes_no_maps(run):
    runner = TorchRefRunner(str(run), None)
    runner.processes = [(Done(), str(run / "torchref_0_asu_0_epoch_3"))]
    runner._reap()
    assert not (run / "diffmaps_epoch_3").exists()


def test_a_failed_map_warns_and_does_not_stop_training(run):
    runner = TorchRefRunner(str(run), None, num_asus=4)  # asu_3 does not exist
    runner.processes = [(Done(), str(run / "torchref_0_asu_0_epoch_3"))]
    with pytest.warns(RuntimeWarning, match="difference maps for epoch_3 failed"):
        runner._reap()
