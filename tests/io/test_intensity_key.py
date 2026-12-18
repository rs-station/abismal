"""`--intensity-key` / `--uncertainty-key` choose the MTZ columns that are merged.

Without them the loader takes the first intensity column, so which estimate a
rotation dataset is merged with (profile-fitted IPR or summation I) depends on
column order. The names match careless.
"""
import numpy as np
import pytest
import reciprocalspaceship as rs

from abismal.io.manager import DataManager
from abismal.io.mtz import MTZLoader


def _merged_columns(loader):
    iobs = np.concatenate([r[5] for r in loader.get_dataset()]).ravel()
    sig = np.concatenate([r[6] for r in loader.get_dataset()]).ravel()
    return iobs, sig


def _expected(mtz, ikey, skey):
    ds = rs.read_mtz(mtz).label_absences()
    ds = ds[~ds.ABSENT]
    return ds[ikey].to_numpy("float32"), ds[skey].to_numpy("float32")


def test_default_is_first_intensity_and_its_own_sigma(conventional_mtz):
    loader = MTZLoader(conventional_mtz)
    loader.get_dataset()
    assert (loader.intensity_key, loader.sigma_key) == ("IPR", "SIGIPR")


@pytest.mark.parametrize("ikey,skey", [("I", "SIGI"), ("IPR", "SIGIPR")])
def test_named_intensity_is_merged(conventional_mtz, ikey, skey):
    """Naming only the intensity pairs it with SIG<key>, and those values are what is read."""
    loader = MTZLoader(conventional_mtz, intensity_key=ikey)
    iobs, sig = _merged_columns(loader)
    assert loader.sigma_key == skey
    ei, es = _expected(conventional_mtz, ikey, skey)
    assert np.isclose(np.sort(iobs), np.sort(ei)).all()
    assert np.isclose(np.sort(sig), np.sort(es)).all()


def test_uncertainty_can_be_named_separately(conventional_mtz):
    loader = MTZLoader(conventional_mtz, intensity_key="I", sigma_key="SIGIPR")
    loader.get_dataset()
    assert (loader.intensity_key, loader.sigma_key) == ("I", "SIGIPR")


def test_missing_column_is_an_error(conventional_mtz):
    with pytest.raises(ValueError, match="NOSUCH"):
        MTZLoader(conventional_mtz, intensity_key="NOSUCH").get_dataset()


def test_manager_forwards_keys(conventional_mtz):
    manager = DataManager(inputs=[conventional_mtz], dmin=None, intensity_key="I")
    data = list(manager.get_dataset())
    iobs = np.concatenate([r[5] for r in data]).ravel()
    ei, _ = _expected(conventional_mtz, "I", "SIGI")
    assert np.isclose(np.sort(iobs), np.sort(ei)).all()


def test_keys_rejected_for_non_mtz_inputs(stills_refl, stills_expt):
    manager = DataManager(inputs=[stills_expt, stills_refl], dmin=None, intensity_key="I")
    with pytest.raises(ValueError, match="MTZ inputs only"):
        manager.get_dataset()


def test_flags_parse():
    from abismal.command_line.parser import parser
    args = parser.parse_args(["x.mtz", "-d", "2", "--intensity-key", "I", "--uncertainty-key", "SIGI"])
    assert (args.intensity_key, args.uncertainty_key) == ("I", "SIGI")
