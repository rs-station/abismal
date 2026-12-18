"""
Weighted difference maps between the ASUs of a --separate run, phased by the TorchRef refinement of one of them.

For each pair of merged outputs from the same epoch, `on` minus `off`, this writes an MTZ with the structure factor
difference DF = F_on - F_off, its uncertainty SigDF, the difference-map weight W (rs-booster's `compute_weights`, as
`rs.diffmap` computes it), the weighted wDF, and the refined model's 2Fo-Fc phase Phi. Open it as a map with amplitude
wDF and phase Phi.
"""
from itertools import combinations, permutations
from os import makedirs
from os.path import join

import numpy as np

# TorchRef's 2Fo-Fc phase column in refined.mtz.
PHASE_KEY = "PHWT"


def amplitudes(mtz_file):
    """
    F and SIGF by Miller index (in the reciprocal ASU) from an abismal MTZ. Anomalous outputs (F(+), F(-)) are combined
    into one amplitude per reflection by inverse-variance weighting, so a difference map can be made from them too.
    """
    import reciprocalspaceship as rs

    ds = rs.read_mtz(str(mtz_file))
    if "F" in ds and "SIGF" in ds:
        return ds[["F", "SIGF"]].dropna().hkl_to_asu()[["F", "SIGF"]]
    if "F(+)" not in ds:
        raise ValueError(f"{mtz_file} has neither F/SIGF nor F(+)/SIGF(+) columns")
    ds = ds[["F(+)", "SIGF(+)", "F(-)", "SIGF(-)"]].stack_anomalous().dropna().hkl_to_asu()
    w = 1. / np.square(ds["SIGF"].to_numpy(float))
    ds = ds.assign(_wF=ds["F"].to_numpy(float) * w, _w=w)
    g = ds.groupby(["H", "K", "L"])[["_wF", "_w"]].sum()
    out = rs.DataSet(
        {"F": g["_wF"] / g["_w"], "SIGF": 1. / np.sqrt(g["_w"])},
        index=g.index, cell=ds.cell, spacegroup=ds.spacegroup,
    )
    return out.astype({"F": "SFAmplitude", "SIGF": "Stddev"})


def difference_map(on_mtz, off_mtz, phase_mtz, out_mtz, phase_key=PHASE_KEY):
    """Write the weighted on - off difference map, phased from `phase_mtz`, to `out_mtz`."""
    import reciprocalspaceship as rs
    from rsbooster.diffmaps.weights import compute_weights

    on, off = amplitudes(on_mtz), amplitudes(off_mtz)
    diff = on.merge(off, left_index=True, right_index=True, suffixes=("_on", "_off"))
    diff["DF"] = (diff["F_on"] - diff["F_off"]).astype("SFAmplitude")
    diff["SigDF"] = np.sqrt(np.square(diff["SIGF_on"].to_numpy(float))
                            + np.square(diff["SIGF_off"].to_numpy(float)))
    diff["SigDF"] = diff["SigDF"].astype("Stddev")
    diff["W"] = compute_weights(diff["DF"], diff["SigDF"], alpha=0.)
    diff["W"] = diff["W"].astype("Weight")

    ref = rs.read_mtz(str(phase_mtz))
    if phase_key not in ref:
        raise ValueError(f"{phase_mtz} has no {phase_key} column")
    ref = ref[[phase_key]].hkl_to_asu()[[phase_key]]
    common = diff.index.intersection(ref.index).sort_values()
    diff = diff.loc[common]
    diff["Phi"] = ref.loc[common, phase_key].astype("Phase")
    diff["wDF"] = (diff["DF"] * diff["W"]).astype("SFAmplitude")
    diff = diff[["DF", "SigDF", "W", "wDF", "Phi"]]
    diff.write_mtz(str(out_mtz))
    return out_mtz


def difference_maps(output_directory, tag, phase_mtz, num_asus, all_pairs=False, phase_key=PHASE_KEY):
    """
    Every pair of asu_<i>_<tag>.mtz, later ASU minus earlier (both orders with `all_pairs`), into
    <output_directory>/diffmaps_<tag>/<on>_minus_<off>.mtz. Returns the files written.
    """
    out_dir = join(output_directory, f"diffmaps_{tag}")
    makedirs(out_dir, exist_ok=True)
    pairs = permutations(range(num_asus), 2) if all_pairs else combinations(range(num_asus), 2)
    written = []
    for off, on in pairs:
        out = join(out_dir, f"{on}_minus_{off}.mtz")
        difference_map(
            join(output_directory, f"asu_{on}_{tag}.mtz"),
            join(output_directory, f"asu_{off}_{tag}.mtz"),
            phase_mtz, out, phase_key=phase_key,
        )
        written.append(out)
    return written
