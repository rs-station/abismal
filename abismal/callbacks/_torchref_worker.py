"""Standalone torchref refinement worker.

Invoked by :class:`abismal.callbacks.torchref.TorchRefRunner` as a detached
subprocess *by file path* (``python /path/to/_torchref_worker.py ...``). Running
it by path — rather than ``python -m abismal.callbacks._torchref_worker`` —
keeps the worker independent of the ``abismal`` package: it needs only torchref
and its own imports. Being a separate process at all is what matters most: a
crash in refinement cannot take training down, and refinement stays off the
GPU training is using.

Refinement protocol (see `run`): the starting model is moved into the merged data's
own cell (see `place_model`), then refined for MACRO_CYCLES cycles of scaling,
coordinates and B-factors, with riding hydrogens and a geometry weight of
GEOMETRY_WEIGHT. The B-factor model, isotropic or anisotropic, is chosen from the
number of work reflections per refined parameter (see `choose_adp_mode`).
Anomalous vs non-anomalous is auto-detected from the MTZ columns.

Anomalous data is passed through as F(+)/F(-) so torchref refines against both
Friedel mates. It then writes ANOM/PANOM difference map coefficients itself, and
the worker runs peak finding on those against the refined model -- the torchref
equivalent of what :class:`abismal.callbacks.peak_finder.AnomalousPeakFinder`
does with phenix.

Pinned to torchref 0.8.1 (see write_model). Requires torchref >= 0.6.x. Up to 0.5.2, loading canonicalized HKLs with
``include_friedel=True`` and kept no signed index, so Friedel mates folded onto
one reflection and no anomalous refinement was possible; this worker used to
average the mates to work around that. 0.6.x keeps a signed ``hkl_anomalous``
alongside the canonical ``hkl``, which made the workaround obsolete -- and
costly: on hewl, averaging gave Rwork/Rfree 0.1671/0.1627 against 0.1589/0.1583
for the two mates refined as independent observations.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

# Invoked by file path, Python prepends this script's directory
# (abismal/callbacks/) to sys.path, where the sibling ``torchref.py`` callback
# module would shadow the installed ``torchref`` package. Drop that entry so
# ``from torchref import ...`` resolves to the real package.
_here = str(Path(__file__).resolve().parent)
sys.path[:] = [p for p in sys.path if p not in ("", _here)]

# Number of scaling + coordinate + ADP-refinement macrocycles.
MACRO_CYCLES = 5

# TorchRef's geometry group weight (its own default is 0.2; the X-ray term is 1.0). Both terms are summed negative
# log-likelihoods, so 0.2 loosens every geometry restraint by about sqrt(5). Measured with coordinate refinement on
# TorchRef 0.8.1 (2026-12-04): at 0.2 the high-resolution benchmarks (hewl, cxidb 61, 62, 81) refine to bond rmsd
# 0.013-0.023 A and angle rmsd 2.0-2.5 deg; at 1.0, 0.007-0.011 A and 1.4-1.7 deg, with R_free the same or better
# (hewl -0.003, cxidb 81 -0.0024) and the work/free gap smaller (cxidb 81 0.043 -> 0.033; the Tarhan ALDH1B1 data at
# 2.7 A, 0.045 -> 0.029, with R_free within 0.002). The best weight depends on resolution, which is TorchRef's to
# choose per dataset eventually; 1.0 was never worse on the gap.
GEOMETRY_WEIGHT = 1.0

# Anisotropic B-factors only when there are at least this many work reflections per refined parameter, counting the
# coordinates: 9 per anisotropic atom (6 U + 3 xyz), 4 per isotropic one; riding hydrogens add none. PDB-REDO's
# working ratio, and TorchRef's default for sizing its ADP fields. Every benchmark and the Tarhan data fall below
# it (hewl 1.1, cxidb 61 2.2, cxidb 62 2.8 even for the anisotropic count), and there isotropic B is what keeps the
# work/free gap small: refining hewl from an independent isomorphous model (5L9J), anisotropic B gave a gap of 0.041
# against 0.020 isotropic, and isotropic gave the better outer shell and anomalous CC.
ADP_ANISO_MIN_REFLECTIONS_PER_PARAMETER = 7.0

# SIMU's deviatoric (anisotropy) sigma, for models refined with anisotropic ADPs.
#
# Going isotropic -> anisotropic adds parameters that are *all* deviatoric, so
# this is the dial that regularizes them; the `adp` group weight scales the
# magnitude channel too and clamps B magnitudes that were already fine.
# Measured on TorchRef 0.8.1 (2026-12-03), 5 macrocycles, epoch-30 merges of
# three seeds on hewl, cxidb 61 and 62 plus the hewl Aimless/DIALS merges,
# 0.2 against torchref's default 1.0:
#
#     Rfree             within +-0.001 on all three
#     work/free gap     hewl +0.022 -> +0.005, cx61 +0.025 -> +0.014,
#                       cx62 +0.021 -> +0.011
#     outer-shell Rfree hewl -0.007, cx61 -0.004, cx62 -0.017
#     anomalous signal  hewl S peak -0.2 sigma, CCanom -0.014; SeMet within noise
#
# The sigma is fixed rather than fitted per epoch: a fit that lands on a
# different value for two runs moves the gap and outer shell by far more than
# seed noise, which hides the merge differences we compare refinements for.
ADP_ANISO_SIGMA = 0.2

# LBFGS max_iter per resolution cutoff during rigid-body refinement.
#
# torchref's CLI default is 30, and its docstring warns that under-converges
# ("9RTS needs >= 100; raise it for production"). Measured on cxidb_81_small
# ep100 rather than assumed -- it is converged by 30 here:
#
#     iter/cutoff    10      30      50     100     200
#     Rwork       0.2010  0.2009  0.2009  0.2009  0.2009
#     Rfree       0.2167  0.2163  0.2164  0.2164  0.2164
#     shift rmsd   0.058   0.060   0.063   0.063   0.062
#
# 30 through 200 agree to 0.0001 in Rfree, i.e. noise, while 100 costs 51.5 s
# against 27.2 s for 30 (rigid-body step alone, CPU, measured sequentially).
# Doubling the cost buys nothing measurable, so 30 it is.
#
# The docstring's warning is about models needing a *large* correction; these
# start 0.06 A out. A molecular-replacement solution could genuinely need more
# iterations, which is what RIGID_BODY_LARGE_SHIFT below exists to flag.
RIGID_BODY_ITER = 30

# Shift (A, rmsd) above which a rigid-body step counts as a large correction.
#
# Convergence was first verified for the ~0.06 A corrections the benchmark models
# need, then for a 1.58 A rmsd (2.69 A max) correction: 7MJC into the Tarhan
# ALDH1B1 crystals, after place_model, where 30 and 100 iterations agreed to
# 0.0002 in the final R_free (0.2377 / 0.2375). A bigger correction is the regime
# torchref's docstring warns about, and nothing else in the output would reveal
# an under-converged step, so say so.
RIGID_BODY_LARGE_SHIFT = 2.0

# Columns rsbooster's peak_report emits, preserved so peaks.csv stays a
# drop-in for anything downstream (abismal-benchmarks/scripts/plot_progress.py
# reads residue/seqid/peakz).
PEAK_COLUMNS = [
    "chain", "seqid", "residue", "name", "dist", "peak", "peakz", "score",
    "scorez", "cenx", "ceny", "cenz", "coordx", "coordy", "coordz",
]

# Z-score cutoff for anomalous peak finding, matching AnomalousPeakFinder.
Z_SCORE_CUTOFF = 5.0

# Target voxel size (A) for the real-space map, and the minimum separation
# between reported peaks. Both are physical, so neither drifts with the data.
#
# This used to be a gemmi `sample_rate`, which is d_min/spacing and therefore
# ties the grid to the resolution: at sample_rate 5 the spacing came out 0.392 A
# on cxidb_81_small but 0.331 A on hewl. Anything measured in voxels then meant
# a different physical size per dataset -- exactly what a benchmark must not do.
# Asking for a voxel size instead pins the spacing (0.294 A on both, gemmi
# rounding grid dimensions up to FFT-friendly sizes, so never coarser).
#
# Why 0.3 A. `peakz` is a max over grid nodes and so is biased low, by more the
# coarser the grid. Measured on cxidb_81_small at the Zn site the bias flattens
# out around 0.3-0.4 A:
#
#     spacing (A)  0.65   0.49   0.39   0.33   0.29   0.24
#     ZN317 peakz 23.50  23.08  24.26  24.29  24.14  24.73
#
# It never fully converges -- the estimator is biased low and only jitters as
# nodes fall differently -- so the value must stay FIXED and identical on both
# sides of any comparison. Removing the bias rather than shrinking it needs
# subpixel refinement around the maximum.
#
# Why 1.0 A separation. peak_local_max keeps only the largest maximum within
# this radius, so it sets the resolving power. hewl has four disulfides
# 2.02-2.05 A apart plus two methionines, so 10 sites is the right answer, and
# the separation has to be comfortably under the S-S distance:
#
#     separation (A)  1.65   1.24   0.99   0.83
#     peaks found        7      9     10     10
#
# 1.0 A resolves all four; 1.65 A silently merges three of them. Raising this
# costs real sites, lowering it starts splitting single atoms.
VOXEL_SIZE_ANGSTROMS = 0.3
PEAK_MIN_DISTANCE_ANGSTROMS = 1.0


def map_grid_size(cell, voxel_size=VOXEL_SIZE_ANGSTROMS):
    """Minimum grid dimensions giving at most `voxel_size` spacing on each axis.

    Passed to gemmi as `min_size`; gemmi rounds each up to an FFT-friendly
    number, so the realised spacing is at most what was asked for. Uses the
    axis step length ``cell.a / nu``, which for a non-orthogonal cell is an
    OVER-estimate of the true perpendicular spacing -- so the resulting grid is
    never coarser than requested, only finer. Measure the realised spacing with
    :func:`grid_spacing`, not by repeating this division.
    """
    return [int(math.ceil(length / voxel_size))
            for length in (cell.a, cell.b, cell.c)]


def grid_step_lengths(grid):
    """Real-space length of a one-voxel step along each index axis (A).

    ``cell.a / nu`` exactly: moving one voxel along index u displaces you by the
    a-axis step vector, whose length is ``cell.a / nu`` for any cell, orthogonal
    or not. Verified on a (40, 45, 50, 50, 55, 60) triclinic cell against
    orthogonalized coordinates -- agreement to 4 decimals.

    Deliberately NOT ``gemmi.Grid.spacing``, which is the perpendicular distance
    between lattice planes, ``1/(n_i a*_i)``. That is always <= the step length
    (0.239 vs 0.299 on the cell above) and answers a different question. An
    earlier version of this module used it here on the theory that the step
    length "over-reported" the spacing; it does, but the spacing is not the
    quantity ``min_distance`` measures, and substituting it inflated the voxel
    count and so overshot the requested separation by 20%.
    """
    cell = grid.unit_cell
    return (cell.a / grid.shape[0],
            cell.b / grid.shape[1],
            cell.c / grid.shape[2])


def peak_min_distance(grid, separation=PEAK_MIN_DISTANCE_ANGSTROMS):
    """`separation` in Angstroms expressed as whole voxels, at least 1.

    skimage suppresses within a Chebyshev radius in index space (its default
    ``p_norm=inf``), so the exclusion region is a CUBE of half-width
    ``min_distance`` voxels, not a sphere. Its real-space extent therefore runs
    from ``m * step`` along an axis to ``sqrt(3) * m * step`` along the body
    diagonal, and no scalar ``min_distance`` can be isotropic on an anisotropic
    grid. Sizing against the coarsest axis bounds the AXIAL extent by the
    request; the diagonal necessarily exceeds it.

    On the real hewl grid (steps 0.294/0.294/0.295 A, m=3) that means maxima
    merge up to 1.53 A apart on the diagonal and resolve at 2.04 A, against an
    S-S distance of 2.02-2.05 A. hewl's four disulfides resolve, but on a ~1%
    margin, not the 2x the axial figure suggests -- so treat
    PEAK_MIN_DISTANCE_ANGSTROMS as having no headroom, and re-measure
    resolution on real data before changing it or VOXEL_SIZE_ANGSTROMS.
    """
    return max(1, int(separation / max(grid_step_lengths(grid))))

# Markers delimiting the machine-readable summary at the end of stdout. Keep
# these in sync with the parser in abismal-benchmarks/scripts/plot_progress.py.
SUMMARY_BEGIN = "=== torchref summary ==="
SUMMARY_END = "=== end torchref summary ==="
PEAKS_BEGIN = "--- peaks.csv ---"
PEAKS_END = "--- end peaks.csv ---"

# The only columns handed to torchref for anomalous data. See prepare_data.
AMPLITUDE_COLUMNS = ("F(+)", "SIGF(+)", "F(-)", "SIGF(-)")

# R-free column names, in the same priority order torchref's reader uses. The
# first entry is what the joined column gets renamed to.
R_FREE_FLAG_NAMES = (
    "R-free-flags", "RFREE", "FreeR_flag", "FREE", "R-free", "Rfree",
    "FREER", "FREE_FLAG",
)


def _is_anomalous(ds):
    """Detect anomalous data from the presence of Friedel-split columns."""
    return "F(+)" in ds.columns


def count_work_reflections(input_mtz):
    """Work-set reflections (unique hkl) in the prepared data: flag 1 in torchref's convention, or 98% of all
    reflections when there are no flags (torchref then draws a random 2% free set)."""
    import reciprocalspaceship as rs

    ds = rs.read_mtz(str(input_mtz))
    if "R-free-flags" in ds.columns:
        return int((ds["R-free-flags"].to_numpy("float64") == 1).sum())
    return int(round(0.98 * len(ds)))


def choose_adp_mode(adp_mode, model_path, n_work):
    """Isotropic or anisotropic B-factors, from the number of work reflections per refined parameter.

    'auto' gives anisotropic B only at ADP_ANISO_MIN_REFLECTIONS_PER_PARAMETER or more work reflections per parameter,
    counting 9 per anisotropic atom and 4 per isotropic one (coordinates included; riding hydrogens add none). The
    atoms that would be anisotropic are torchref's default selection, every non-water heavy atom; waters stay
    isotropic. The model's own ANISOU records, including ones written from a TLS model, are not consulted: below the
    threshold they become isotropic B. An explicit 'isotropic' or 'anisotropic' is used as given.
    """
    import gemmi

    st = gemmi.read_structure(str(model_path))
    heavy = [(r.name, a) for ch in st[0] for r in ch for a in r if a.element.name not in ("H", "D")]
    n_water = sum(1 for name, _ in heavy if name in ("HOH", "WAT", "DOD"))
    n_aniso = len(heavy) - n_water
    iso_ratio = n_work / max(4 * len(heavy), 1)
    aniso_ratio = n_work / max(9 * n_aniso + 4 * n_water, 1)
    if adp_mode == "auto":
        mode = "anisotropic" if aniso_ratio >= ADP_ANISO_MIN_REFLECTIONS_PER_PARAMETER else "isotropic"
        why = f"auto, threshold {ADP_ANISO_MIN_REFLECTIONS_PER_PARAMETER:g}"
    else:
        mode, why = adp_mode, "as requested"
    print(
        f"adp-mode {mode} ({why}): {n_work} work reflections, {len(heavy)} non-hydrogen atoms; "
        f"{iso_ratio:.1f} reflections per parameter isotropic, {aniso_ratio:.1f} anisotropic",
        flush=True,
    )
    return mode


def place_model(model_path, cell, out_dir):
    """Write the starting model into the merged data's cell, and return the new file's path.

    The whole asymmetric unit is translated so its centroid keeps its fractional coordinates; the molecule itself is
    not scaled, so its geometry is unchanged. That is how a crystal expands or contracts: the lattice changes, the
    molecules much less. Everything else in the file is kept (waters, ligands, alternate conformations, hydrogens,
    B-factors, ANISOU). A model whose cell already matches only gets the data's cell.

    This replaces stamping the model's cell onto the data, which refined against density shrunk or stretched into
    the model's cell. On the Tarhan ALDH1B1 data against 7MJC (cell 3-4% smaller, 100 K), refining in the data's cell
    from this placement, with coordinate refinement, gave R_free 0.237-0.246 against 0.254-0.262 stamped, clashscore
    4-5 against 11-13, and kept the A-B dimer at 37.4 A where stamping squeezed it to 36.2 (7MJC: 37.1). Keeping the
    fractional coordinates instead (scaling the molecule with the lattice) stretches every bond by the cell change,
    and at GEOMETRY_WEIGHT the restraints cannot undo 3-4%: R_free 0.277-0.299. The output follows the input format.
    """
    import gemmi

    model_path = Path(model_path)
    st = gemmi.read_structure(str(model_path))
    old = gemmi.UnitCell(*st.cell.parameters)   # a copy: st.cell changes below
    atoms = [a for model in st for ch in model for r in ch for a in r]
    centroid = np.mean([[a.pos.x, a.pos.y, a.pos.z] for a in atoms], axis=0)
    moved = np.array(cell.orthogonalize(old.fractionalize(gemmi.Position(*centroid))).tolist())
    shift = moved - centroid
    for a in atoms:
        a.pos = gemmi.Position(a.pos.x + shift[0], a.pos.y + shift[1], a.pos.z + shift[2])
    st.cell = cell
    st.setup_cell_images()
    diff = max(abs(c - o) / o for c, o in zip(cell.parameters[:3], old.parameters[:3]))
    print(
        f"model cell {tuple(round(x, 3) for x in old.parameters)} -> data cell "
        f"{tuple(round(x, 3) for x in cell.parameters)} (largest axis change {100 * diff:.2f}%); "
        f"asymmetric unit moved {np.linalg.norm(shift):.2f} A",
        flush=True,
    )
    if model_path.suffix.lower() in (".cif", ".mmcif"):
        out = Path(out_dir) / "input_model.cif"
        st.make_mmcif_document().write_file(str(out))
    else:
        out = Path(out_dir) / "input_model.pdb"
        st.write_pdb(str(out))
    return out

def adp_restraint_spec(adp_mode, aniso_sigma):
    """The ADP restraint parameters this worker owns, as {component: {attr: value}}.

    One place that says what we intend, so `apply_adp_restraints` can re-assert
    it after anything that rebuilds the targets. Empty for isotropic runs, which
    keep torchref's defaults on every channel.
    """
    if adp_mode == "anisotropic" and aniso_sigma is not None:
        # Only the anisotropy channel is touched; the `adp` group weight and the
        # magnitude sigmas keep torchref's defaults.
        return {"simu": {"simu_sigma_aniso": float(aniso_sigma)}}
    return {}


def apply_adp_restraints(ref, spec, where):
    """(Re)apply ADP component restraint parameters and verify they took.

    torchref keeps these on the ADP *target objects*, and
    `Refinement._init_targets` rebuilds those from scratch passing no restraint
    parameters -- once per resolution cutoff inside `refine_rigid_body`, and
    again on the ensemble and `create_from_state_dict` paths. A rebuild
    therefore resets whatever we set back to the component defaults
    (`simu_sigma` 2.0, `simu_sigma_aniso` 1.0), silently: no error, no warning,
    and the run continues at a restraint weight nobody chose.

    So the worker holds its own copy and re-asserts it. The call is idempotent
    and costs nothing measurable, so it goes at the top of every macrocycle
    rather than only where a rebuild is known to happen today -- that way
    enabling rigid body later cannot quietly invalidate a fitted sigma.

    The read-back assert is the point. Without it this helper would fail the
    same silent way the bug does if torchref ever renames an attribute.

    Group *weights* need no propagation: `ref.weighting` lives on the Refinement,
    not on the targets, and survives rigid body and macrocycles untouched
    (verified 2026-08-20). Only these component sigmas are at risk.

    Fixed upstream on kmdalton/TorchRef branch
    `fix/adp-restraint-config-lost-on-rebuild`, which adds an `adp_restraints=`
    constructor argument that reapplies on every rebuild. Delete this helper and
    pass that instead once it lands.
    """
    if not spec:
        return
    for component, attrs in spec.items():
        target = ref.adp_target[component]
        for attr, value in attrs.items():
            # Check BEFORE setting. setattr on a plain object happily creates a
            # new instance attribute, so a read-back after the fact returns what
            # we just wrote no matter what the real knob is called -- the check
            # would pass while the restraint stayed at its default.
            if not hasattr(target, attr):
                raise RuntimeError(
                    f"adp/{component} has no attribute {attr!r} at {where}; "
                    "torchref renamed or removed it, and setting it here would "
                    "silently do nothing."
                )
            setattr(target, attr, value)
            got = getattr(target, attr)
            if abs(float(got) - float(value)) > 1e-5:
                raise RuntimeError(
                    f"adp/{component}.{attr} did not stick at {where}: "
                    f"set {value:g}, read back {float(got):g}. The setter "
                    "clamped or rejected the value."
                )


def restraint_audit(ref, spec):
    """One-line summary of what the restraints and weights actually are.

    Printed per macrocycle so a run's log carries evidence of the values it used
    rather than the values it was asked for -- the distinction this whole helper
    exists to preserve.
    """
    bits = []
    for component, attrs in (spec or {}).items():
        for attr in attrs:
            bits.append(f"{component}.{attr}={float(getattr(ref.adp_target[component], attr)):g}")
    try:
        weights = ref.weighting(ref.complete_loss_state())
    except Exception as err:  # noqa: BLE001 - see below
        # Broad, but reported rather than swallowed. This is a print-only
        # helper: it must not be able to abort a refinement, and it must not go
        # quiet either -- its whole job is making silent restraint loss visible.
        bits.append(f"w[adp]=<unavailable: {type(err).__name__}>")
    else:
        bits.append(f"w[adp]={float(weights.get('adp', float('nan'))):g}")
    return "  ".join(bits)


def run_rigid_body(ref, spec, iterations=RIGID_BODY_ITER):
    """Per-chain rigid-body refinement, then put the scaler and restraints back.

    Three things have to follow the rigid-body step, and all three are easy to
    miss because omitting any of them fails quietly rather than loudly:

    1. `get_scales()`. The scaler was fitted against the old coordinates, and
       the bulk-solvent mask was built from them. Rebuilding is also what makes
       the stale `Scaler._f_sol_raw` cache irrelevant -- torchref's macrocycle
       loop calls `solvent.update_solvent()` without clearing that cache, so the
       rebuilt mask would otherwise never reach F_calc. Inert while coordinates
       are frozen; live the moment rigid body moves them.
    2. Re-assert the ADP restraints. `refine_rigid_body` rebuilds the ADP
       targets once per resolution cutoff, resetting component sigmas to their
       defaults. See apply_adp_restraints.
    3. Report the shift. A rigid-body step that moved nothing means the model
       was already in register, which is worth knowing; a large shift is worth
       knowing for the opposite reason.

    Runs before the macrocycle loop, matching the benchmark's phenix protocol
    (`strategy = *rigid_body *individual_adp`) -- and phenix likewise runs it
    once, up front, not per macrocycle.
    """
    import torch

    with torch.no_grad():
        before = ref.model.xyz().detach().clone()

    rw0, rf0 = ref.get_rfactor()
    ref.refine_rigid_body(iterations_per_step=iterations)

    # Scaler and solvent mask were fitted against the pre-shift coordinates.
    ref.get_scales()
    # And the ADP targets were just rebuilt out from under us.
    apply_adp_restraints(ref, spec, "rigid body")

    with torch.no_grad():
        shift = (ref.model.xyz().detach() - before).norm(dim=-1)
        rmsd = float(shift.pow(2).mean().sqrt())
        dmax = float(shift.max())
    rw, rf = ref.get_rfactor()
    print(
        f"Rigid body ({iterations} iter/cutoff): "
        f"Rwork {rw0:.4f}->{rw:.4f}  Rfree {rf0:.4f}->{rf:.4f}  "
        f"shift rmsd={rmsd:.3f} A max={dmax:.3f} A",
        flush=True,
    )
    if rmsd > RIGID_BODY_LARGE_SHIFT and iterations < 100:
        print(
            f"    NOTE: {rmsd:.3f} A is a large correction, beyond the regime "
            f"where {RIGID_BODY_ITER} iterations were shown to converge. "
            "Consider --torchref-rigid-body-iter 100 (or --rigid-body-iter "
            "when driving this worker directly).",
            flush=True,
        )


def _pick_free_value(values, counts, r_free_mtz):
    """Infer which flag value marks the free set: the minority of two values.

    Only safe for the two-value case. Multi-bin flag sets (phenix/CCP4 write
    0..19 and nominate one bin as the test set) are ambiguous by construction,
    so those must say which value they mean.
    """
    if len(values) == 2:
        return int(values[int(counts[0] > counts[1])])
    listing = ", ".join(f"{v}: {c}" for v, c in zip(values, counts))
    raise ValueError(
        f"Cannot infer the free-set flag value in {r_free_mtz}: found "
        f"{len(values)} distinct values ({listing}). Multi-bin flag sets are "
        "ambiguous -- pass --r-free-value to say which one is the test set."
    )


def join_r_free_flags(ds, r_free_mtz, r_free_value=None):
    """Attach an external R-free set to the reflections torchref will refine on.

    abismal's per-epoch MTZ carries no R-free flags, so without this torchref
    generates a fresh random 2% set on every load -- which makes Rfree noisy
    from epoch to epoch and not comparable to a phenix run using a fixed set.

    The flags are matched on Miller index, so the file may cover more
    reflections than the merged data; unmatched reflections are left unflagged
    and torchref puts them in the working set.

    ``r_free_value`` names the integer that marks a *free* reflection -- the
    equivalent of the phenix GUI's test-flag value. When omitted it is inferred
    for two-valued flag sets. Flags are then rewritten to torchref's own
    convention (0 = free, 1 = work), which sidesteps the guess-and-flip
    heuristic in its MTZ reader: that heuristic looks at what fraction of the
    values are 0 and inverts if it exceeds half, so it can reach a different
    verdict on a merged subset than on the full flag file.
    """
    import numpy as np
    import reciprocalspaceship as rs

    flags = rs.read_mtz(str(r_free_mtz))
    key = next((k for k in R_FREE_FLAG_NAMES if k in flags.columns), None)
    if key is None:
        raise ValueError(
            f"No R-free column in {r_free_mtz}. Looked for "
            f"{', '.join(R_FREE_FLAG_NAMES)}; found {list(flags.columns)}."
        )

    flags = flags[[key]]
    flags = flags.loc[~flags.index.duplicated()]

    raw = flags[key].to_numpy("float64")
    present = raw[np.isfinite(raw)].astype("int32")
    values, counts = np.unique(present, return_counts=True)

    if r_free_value is None:
        free_value = _pick_free_value(values, counts, r_free_mtz)
        how = "inferred"
    else:
        free_value = int(r_free_value)
        how = "given"
        if free_value not in values.tolist():
            raise ValueError(
                f"--r-free-value {free_value} does not occur in {r_free_mtz}; "
                f"it holds {', '.join(str(v) for v in values.tolist())}."
            )

    # Rewrite to torchref's convention: 0 marks the test set, 1 the work set.
    flags[R_FREE_FLAG_NAMES[0]] = np.where(
        raw == free_value, 0, 1
    ).astype("int32")
    flags = flags[[R_FREE_FLAG_NAMES[0]]].astype({R_FREE_FLAG_NAMES[0]: "MTZInt"})

    # Match on Miller index only. rs.DataSet.join otherwise refuses operands
    # whose cells differ by more than 0.5% in any parameter, and the flag file's
    # cell is its own -- typically the one the R-free set was generated with,
    # which need not agree with the model to within that. Cell agreement is not
    # a precondition for matching hkl, so the check is dropped; the half of it
    # that does matter, the spacegroup, is kept explicitly below, and a join
    # that lands on the wrong ASU still trips the `matched == 0` guard.
    if ds.spacegroup is not None and flags.spacegroup is not None:
        if ds.spacegroup.xhm() != flags.spacegroup.xhm():
            raise ValueError(
                f"{r_free_mtz} is in spacegroup {flags.spacegroup.xhm()!r} but "
                f"the merged data are in {ds.spacegroup.xhm()!r}; R-free flags "
                "cannot be matched across spacegroups."
            )
    out = ds.join(flags, how="left", check_isomorphous=False)
    joined = out[R_FREE_FLAG_NAMES[0]].to_numpy("float64")
    matched = int(np.isfinite(joined).sum())
    if matched == 0:
        raise ValueError(
            f"No reflection in {r_free_mtz} matched the merged data. The flags "
            "are probably on a different asymmetric unit or cell."
        )

    n_free = int((joined == 0).sum())
    free_pct = 100.0 * n_free / matched
    print(
        f"joined R-free flags from {r_free_mtz} (column {key!r}, free value "
        f"{free_value} [{how}]): {matched}/{len(out)} reflections matched, "
        f"{n_free} free ({free_pct:.1f}%)",
        flush=True,
    )
    if free_pct > 50.0:
        print(
            f"WARNING: {free_pct:.1f}% of matched reflections are in the free "
            "set. That is almost certainly the wrong --r-free-value, and "
            "torchref's reader will invert it back.",
            flush=True,
        )
    return out


def prepare_data(mtz_path, pdb_path, out_dir, r_free_mtz=None,
                 r_free_value=None):
    """Read the abismal MTZ, prepare it for torchref, and write a temp copy.

    F(+)/F(-) are passed through untouched: torchref keeps a signed
    ``hkl_anomalous`` index and refines against both Friedel mates, so there is
    nothing to merge here. The data keep their own cell; `place_model` moves the
    model into it.

    Returns ``(input_mtz_path, anomalous)``.
    """
    import gemmi
    import reciprocalspaceship as rs

    ds = rs.read_mtz(str(mtz_path))
    anomalous = _is_anomalous(ds)
    print(
        f"{len(ds)} reflections, anomalous={anomalous}"
        + (" (both Friedel mates go to refinement)" if anomalous else ""),
        flush=True,
    )

    # Keep ONLY the amplitude columns. abismal also writes I(+)/I(-) and
    # E(+)/E(-); left in place, torchref's reader prefers the intensities and
    # re-derives F from them via French-Wilson, silently ignoring the structure
    # factors we actually want to refine against. The benchmark's phenix config
    # disables exactly this (`french_wilson_scale = False`, amplitudes selected).
    #
    # This is a whitelist rather than a blacklist on purpose: the previous
    # blacklist tested `isinstance(dtype, rs.IntensityDtype)`, which is False
    # for the `FriedelIntensity` dtype of I(+)/I(-), so it dropped nothing at
    # all on anomalous data -- the case that matters.
    keep = [c for c in (AMPLITUDE_COLUMNS if anomalous else ("F", "SIGF"))
            if c in ds.columns]
    if keep:
        dropped = [c for c in ds.columns if c not in keep]
        if dropped:
            print(f"keeping {keep}, dropping {dropped}", flush=True)
        ds = ds[keep]
    else:
        print(
            "WARNING: no amplitude columns found; leaving the data as-is, so "
            "torchref will derive amplitudes from whatever it does find.",
            flush=True,
        )


    if r_free_mtz is not None:
        ds = join_r_free_flags(ds, r_free_mtz, r_free_value=r_free_value)

    # Named to end in 'data.mtz' so the GUI result-viewer's exclusion glob skips
    # it and only picks up the refined output mtz.
    input_mtz = Path(out_dir) / "input_data.mtz"
    ds.write_mtz(str(input_mtz))
    return str(input_mtz), anomalous



def periodic_peak_indices(arr, min_distance, threshold):
    """Local maxima of a periodic map, as indices into ``arr``.

    Pad with wrapped copies so every voxel inside the real cell sees its true
    periodic neighbourhood, run peak_local_max, then CROP back to the real
    extent. Cropping rather than folding the padding detections back with a
    modulo is what makes this exact: a padding detection is by construction a
    duplicate of one inside the cell, so discarding it loses nothing and cannot
    double-count. Verified exactly roll-invariant over 9 shifts; folding was not.

    `exclude_border=False` is required -- the default silently drops maxima
    within `min_distance` of the array edge, which for a periodic map is not a
    border at all.
    """
    from skimage.feature import peak_local_max

    pad = int(min_distance)
    padded = np.pad(arr, pad, mode="wrap")
    pk = peak_local_max(
        padded, min_distance=min_distance, threshold_abs=threshold,
        exclude_border=False,
    )
    n = np.array(arr.shape)
    inside = np.all((pk >= pad) & (pk < pad + n), axis=1)
    return pk[inside] - pad


def dedup_symmetry(idx, shape, spacegroup):
    """Keep one representative per symmetry-equivalent group of peaks.

    peak_local_max sees a P1 map and reports all N copies of every peak; gemmi's
    flood fill dedupes internally with an ASU mask. Canonicalise rather than
    mask: map each peak through every operator and key on the lexicographically
    smallest grid index. Masking would drop a peak whose maximum happens to sit
    on the far side of an ASU boundary; canonicalising cannot.

    `idx` must be sorted by descending height, so each group keeps its strongest
    member.
    """
    if len(idx) == 0:
        return idx
    ops = list(spacegroup.operations())
    n = np.array(shape, dtype=float)
    ni = np.array(shape)
    seen, keep = set(), []
    for i, frac in enumerate(idx / n):
        key = min(
            tuple(np.mod(np.round(np.mod(op.apply_to_xyz(list(frac)), 1.0) * n).astype(int), ni))
            for op in ops
        )
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return idx[keep]


def _peak_region(arr, index, radius, threshold):
    """Offsets and values of the above-threshold voxels around one peak.

    Offsets are relative to the peak, so unit-cell wrapping needs no special
    case. Used for the integrated score and the intensity-weighted centroid,
    keeping both comparable to what the flood fill reported.
    """
    n = np.array(arr.shape)
    rng = [np.arange(-radius, radius + 1)] * 3
    off = np.stack(np.meshgrid(*rng, indexing="ij"), axis=-1).reshape(-1, 3)
    off = off[(off ** 2).sum(axis=1) <= radius ** 2]
    vals = arr[tuple(np.mod(index + off, n).T)]
    keep = vals >= threshold
    return off[keep], vals[keep]


def peaks_by_local_max(structure, grid, z_score_cutoff,
                       min_distance=None, distance_cutoff=4.0):
    """Anomalous peaks via skimage's peak_local_max, in peak_report's schema.

    Replaces gemmi flood fill (rsbooster's ``peak_report``). A local maximum is
    one voxel larger than its neighbours, so it has no volume to lose as the
    threshold rises -- which removes the failure mode flood fill has, where a
    blob evaporates under gemmi's hard 3-voxel floor and a genuine site vanishes
    from the table. Results are identical from 0 to 5 sigma, so the detection
    threshold is simply the reporting cutoff; no margin heuristic is needed.

    It also resolves peaks the flood fill merges: on hewl this reports both
    sulfurs of all four disulfides (10 peaks) where flood fill reported one per
    disulfide (6).
    """
    import gemmi
    import pandas as pd

    arr = np.array(grid, copy=False)
    if min_distance is None:
        min_distance = peak_min_distance(grid)
    mu, sd = float(arr.mean()), float(arr.std())
    threshold = mu + z_score_cutoff * sd

    idx = periodic_peak_indices(arr, min_distance, threshold)
    if len(idx) == 0:
        return pd.DataFrame(columns=PEAK_COLUMNS)
    idx = idx[np.argsort(-arr[tuple(idx.T)])]
    idx = dedup_symmetry(idx, arr.shape, grid.spacegroup)

    model, cell = structure[0], structure.cell
    ns = gemmi.NeighborSearch(model, cell, distance_cutoff).populate()
    voxel_volume = cell.volume / arr.size
    n = np.array(arr.shape, dtype=float)

    rows, n_unmatched = [], 0
    for i in idx:
        peak_value = float(arr[tuple(i)])
        off, vals = _peak_region(arr, i, min_distance, threshold)
        score = float(vals.sum()) * voxel_volume
        # Intensity-weighted centroid, in offsets from the peak so that wrapping
        # is automatic. This is the flood fill's position convention; the peak
        # voxel alone sits systematically further from the atom.
        centroid_idx = i + (off * vals[:, None]).sum(axis=0) / vals.sum()
        centroid = cell.orthogonalize(gemmi.Fractional(*(centroid_idx / n)))

        # `dedup_symmetry` keeps whichever symmetry copy was strongest, so the
        # centroid can sit anywhere in the cell while the matched atom sits in
        # the model's own copy -- 60-120 A apart in practice, with `dist`
        # reporting the true symmetry-aware separation between them.
        #
        # Move the CENTROID onto the model's frame, not the atom onto the
        # peak's. `coord*` must stay the position that appears in the PDB, since
        # rsbooster's peak_report writes `cra.atom.pos` there and callers join
        # peaks.csv back to the model by coordinate. Reporting a symmetry image
        # present in no file would satisfy |cen - coord| == dist while breaking
        # every such consumer.
        best = None
        for mark in ns.find_atoms(centroid):
            cra = mark.to_cra(model)
            image = cell.find_nearest_pbc_image(centroid, cra.atom.pos, mark.image_idx)
            dist = image.dist()
            if best is None or dist < best[0]:
                best = (dist, cra, cell.find_nearest_pbc_position(
                    cra.atom.pos, centroid, mark.image_idx, True))
        if best is None or best[0] > distance_cutoff:
            n_unmatched += 1
            continue
        dist, cra, peak_pos = best
        rows.append({
            "chain": cra.chain.name,
            "seqid": cra.residue.seqid.num,
            "residue": cra.residue.name,
            "name": "" if cra.residue.is_water() or len(cra.residue) == 1 else cra.atom.name,
            "dist": dist,
            "peak": peak_value,
            "peakz": (peak_value - mu) / sd,
            "score": score,
            "scorez": score / sd,
            "cenx": peak_pos.x, "ceny": peak_pos.y, "cenz": peak_pos.z,
            "coordx": cra.atom.pos.x, "coordy": cra.atom.pos.y, "coordz": cra.atom.pos.z,
        })
    if n_unmatched:
        print(
            f"  {n_unmatched} peak(s) had no atom within {distance_cutoff:g} A "
            "and were dropped",
            flush=True,
        )
    return pd.DataFrame(rows, columns=PEAK_COLUMNS)


def rescale_mtz_to_absolute(refined_mtz, refinement):
    """Put the refined mtz's amplitudes on an absolute (electron) scale.

    abismal merges on an arbitrary scale. torchref refines against those
    amplitudes and scales its calculated structure factors *down* to match, so
    every amplitude it writes -- F-obs, F-model, FWT, DELFWT, ANOM -- inherits
    that scale. On hewl it runs ~200x below absolute, which makes the 2Fo-Fc map
    rmsd 0.0018 instead of ~0.4. Nothing is wrong with the maps: peak heights in
    rmsd are unaffected, and so are the R-factors, since a scale cancels. But a
    viewer that shows an absolute contour level shows ~0.003, and coot's initial
    1.5-rmsd level then reads as 0.00 -- which is what phenix output does not do,
    because phenix reports on the model's absolute scale.

    The factor comes from the refiner, as the ratio of ``|F_calc|`` (from the
    model, absolute) to ``|scaler(F_calc)|`` (the scale the mtz is written on).
    Note that ``Scaler.get_scale()`` is *not* this number: it is the geometric
    mean of the per-bin log scale only, while ``Scaler.forward`` also applies a
    per-bin B, anisotropy and bulk solvent. On hewl get_scale() overshoots by
    1.56x, and the residual is flat across resolution -- it is not a subtlety
    that averages out. Taking the ratio of the two structure factor sets picks up
    every term the scaler applies.

    Also wraps PANOM into [-180, 180]. torchref writes the anomalous phase as
    ``phase - 90`` without wrapping, so it comes out spanning [-450, 90]. Phases
    are periodic, so this is cosmetic, but it is out of range for the column type
    and trips up anything that validates it.
    """
    import gemmi
    import numpy as np
    import torch

    absolute = None
    try:
        with torch.no_grad():
            f_abs = refinement.get_F_calc().detach().cpu().numpy().ravel()
            f_scaled = refinement.get_F_calc_scaled().detach().cpu().numpy().ravel()
    except Exception as error:  # pragma: no cover - depends on the torchref build
        print(
            f"could not read F_calc from the refiner ({error}); "
            "leaving the mtz on its input scale",
            flush=True,
        )
    else:
        usable = (
            np.isfinite(f_abs) & np.isfinite(f_scaled)
            & (f_abs > 0) & (f_scaled > 0)
        )
        if usable.sum() < 100:
            print(
                f"only {usable.sum()} reflections usable for absolute scaling; "
                "leaving the mtz on its input scale",
                flush=True,
            )
        else:
            # Least squares through the origin, so strong reflections -- where the
            # scale is best determined -- dominate.
            candidate = float(
                (f_abs[usable] * f_scaled[usable]).sum() / (f_scaled[usable] ** 2).sum()
            )
            if np.isfinite(candidate) and candidate > 0:
                absolute = candidate
            else:
                print(
                    f"absolute scale came out {candidate}; "
                    "leaving the mtz on its input scale",
                    flush=True,
                )

    mtz = gemmi.read_mtz_file(str(refined_mtz))
    for column in mtz.columns:
        # Amplitudes, anomalous amplitudes (G) and their sigmas (L/Q) all carry the
        # scale. Phases (P), Miller indices (H) and the R-free flags (I) must not.
        if absolute is not None and column.type in ("F", "G", "L", "Q", "D"):
            np.array(column, copy=False)[:] *= absolute
        elif column.label == "PANOM":
            phase = np.array(column, copy=False)
            phase[:] = (phase + 180.0) % 360.0 - 180.0

    mtz.write_to_file(str(refined_mtz))
    if absolute is not None:
        print(f"scaled refined.mtz to absolute (k={absolute:.1f})", flush=True)
    return absolute


def find_anomalous_peaks(refined_mtz, pdb_file, out_csv,
                         z_score_cutoff=Z_SCORE_CUTOFF):
    """Search torchref's anomalous difference map for peaks near the model.

    ANOM/PANOM come straight out of ``write_out_mtz`` on anomalous data, so the
    map is built from the anomalously refined model rather than reconstructed
    here. ``rescale_mtz_to_absolute`` has run by this point, so the ``peak`` and
    ``score`` columns are on an absolute scale; ``peakz``/``scorez`` are rmsd
    ratios and do not depend on it either way.

    """
    import gemmi
    import reciprocalspaceship as rs

    ds = rs.read_mtz(str(refined_mtz))
    missing = [c for c in ("ANOM", "PANOM") if c not in ds.columns]
    if missing:
        print(
            f"refined mtz has no {'/'.join(missing)} column; skipping peak "
            f"finding (columns: {', '.join(ds.columns)})",
            flush=True,
        )
        return None

    structure = gemmi.read_pdb(str(pdb_file))
    mtz = ds[["ANOM", "PANOM"]].to_gemmi()
    grid = mtz.transform_f_phi_to_map(
        "ANOM", "PANOM", min_size=map_grid_size(structure.cell)
    )
    spacing = grid_step_lengths(grid)
    print(
        f"anomalous map grid {tuple(grid.shape)} "
        f"(spacing {spacing[0]:.3f}/{spacing[1]:.3f}/{spacing[2]:.3f} A, "
        f"target {VOXEL_SIZE_ANGSTROMS} A)",
        flush=True,
    )

    min_distance = peak_min_distance(grid)
    report = peaks_by_local_max(
        structure, grid, z_score_cutoff, min_distance=min_distance
    )
    print(
        f"peak_local_max (min_distance {min_distance} voxels "
        f"= {min_distance * max(spacing):.2f} A, requested "
        f"{PEAK_MIN_DISTANCE_ANGSTROMS:g} A): {len(report)} peaks at or above "
        f"{z_score_cutoff:g} sigma",
        flush=True,
    )
    report.to_csv(str(out_csv), index=False)
    print(
        f"found {len(report)} anomalous peaks above {z_score_cutoff} sigma -> {out_csv}",
        flush=True,
    )
    return report


def write_model(ref, out_dir, macro_cycles, rigid_body, refine_xyz, adp_mode):
    """
    Write refined.pdb and refined.cif exactly as the torchref CLI does, header
    and all, and return the PDB's path. The header (REMARK 3 statistics, which
    of the starting model's records survive) is torchref's to get right, so any
    fix belongs upstream, not here. The namespace only describes our protocol
    for the TARGET and OPTIMIZER lines; it steers nothing.

    ``write_refinement_outputs`` is not public API and its signature changed
    between 0.6.3 and 0.8.1, which is why the torchref extra is pinned exactly.
    """
    from torchref.cli._common import write_refinement_outputs

    steps = (["RIGID BODY"] if rigid_body else []) + (["XYZ"] if refine_xyz else []) + ["ADP"]
    args = argparse.Namespace(
        output_format="both", no_header=False, verbose=0,
        title=None, authors=None, output_remarks=None,
        xray_mode="ml", n_cycles=macro_cycles, mode=" + ".join(steps),
        adp_mode=adp_mode, scale_target="ml_noalpha",
    )
    return write_refinement_outputs(ref, Path(out_dir), args)["pdb"]


def run(mtz_path, pdb_path, out_dir, device="cpu", macro_cycles=MACRO_CYCLES,
        z_score_cutoff=Z_SCORE_CUTOFF, r_free_mtz=None, r_free_value=None,
        wavelength=None, adp_mode="auto", adp_aniso_sigma=ADP_ANISO_SIGMA,
        rigid_body=True, rigid_body_iter=RIGID_BODY_ITER, refine_xyz=True,
        geometry_weight=GEOMETRY_WEIGHT):
    import gemmi
    import torch
    from torchref import LBFGSRefinement
    from torchref.refinement.base_refinement import DEFAULT_GROUP_WEIGHTS
    from torchref.refinement.weighting import ManualWeighting

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    input_mtz, anomalous = prepare_data(
        mtz_path, pdb_path, out_dir, r_free_mtz=r_free_mtz,
        r_free_value=r_free_value,
    )
    print(f"anomalous={anomalous}  device={device}", flush=True)

    # Refine in the data's own cell: move the model there rather than relabel the data with the model's cell.
    pdb_path = place_model(pdb_path, gemmi.read_mtz_file(str(input_mtz)).cell, out_dir)
    adp_mode = choose_adp_mode(adp_mode, pdb_path, count_work_reflections(input_mtz))
    dev = torch.device(device)
    # Only pass a wavelength when one was supplied, so torchref's own default
    # (1.0) stays the single source of truth otherwise. It drives the f'/f''
    # correction; on hewl it moved R by <0.001, but it matters more for heavier
    # anomalous scatterers and for wavelengths near an edge.
    kwargs = {} if wavelength is None else {"wavelength": float(wavelength)}

    def build(aniso_sigma):
        r = LBFGSRefinement(
            data_file=input_mtz,
            pdb=str(pdb_path),
            device=dev,
            adp_mode=adp_mode,
            # Read's MLF sigma_A likelihood: variance eps*beta, conditional
            # mean alpha*|F_calc|. torchref's default and the state of the art.
            target_mode="ml",
            # The scale fit gets the same sigma_A likelihood, with the Luzzati
            # coupling pinned at 1 -- alpha is degenerate with the scale being
            # fitted, so torchref admits only {nll, ml_noalpha} here. The
            # default `nll` is a plain sigma-weighted Gaussian with no
            # model-error term at all, and its per-bin log_scale can collapse
            # in weak shells: on the phenix reference amplitudes that cost
            # 0.022 in Rfree (0.1771 -> 0.1547).
            scale_target="ml_noalpha",
            # Refine against abismal's structure factors, never a French-Wilson
            # re-derivation from intensities. prepare_data already withholds
            # the intensity columns; this makes the intent explicit and holds
            # even if a future abismal output sneaks one back in. Matches the
            # benchmark's phenix config (`french_wilson_scale = False`).
            french_wilson=False,
            # Hydrogens, if the model has any, ride on their parent atoms: their coordinates are never refined.
            hydrogens="keep",
            hydrogen_mode="riding",
            **kwargs,
        )
        # The geometry group weight (see GEOMETRY_WEIGHT), set as the torchref CLI's --weights does.
        r.weighting = ManualWeighting({**DEFAULT_GROUP_WEIGHTS, "geometry": float(geometry_weight)})
        r.reset_loss_state()
        apply_adp_restraints(
            r, adp_restraint_spec(adp_mode, aniso_sigma), "construction"
        )
        return r

    if adp_mode != "anisotropic":
        sigma = None
        print("isotropic ADPs: no anisotropy restraint", flush=True)
    else:
        sigma = float(adp_aniso_sigma)
        print(f"adp aniso sigma: {sigma:g}", flush=True)

    ref = build(sigma)

    # Start from the model's own B-factors. The flat reset that used to sit here was for models refined against
    # these very data, so their B-factors could not flatter the R-factors; with a model from another crystal or
    # data set there is nothing to protect against, and on hewl skipping it changed R_free by less than 0.001.
    #
    # get_scales() is a cold start: it fits the scale, solvent and anisotropy terms afresh. Called once here, as
    # torchref's docs say; refine_scaler() refits them warm inside the loop.
    ref.get_scales()
    rw0, rf0 = ref.get_rfactor()
    print(f"Initial: Rwork={rw0:.4f}  Rfree={rf0:.4f}", flush=True)
    print(
        f"protocol: {macro_cycles} cycles of scale"
        + (" + coordinates" if refine_xyz else "")
        + f" + B-factors ({adp_mode}), riding hydrogens, geometry weight {float(geometry_weight):g}"
        + (", after a rigid-body step" if rigid_body else ""),
        flush=True,
    )

    # Each cycle: bulk solvent and scale, then coordinates, then B-factors -- torchref's own
    # LBFGSRefinement.refine() order. Coordinates are refined by default: a starting model from another crystal or
    # data set has to move (Tarhan ALDH1B1 from 7MJC: R_free 0.272 -> 0.242), and with isotropic B and the geometry
    # weight above, hewl refined from an independent isomorphous model (5L9J) improved too (R_free 0.2285 -> 0.2136,
    # anomalous CC 0.603 -> 0.650). The exception is a model already refined against these very data, which has
    # nothing left to gain from moving; fixed_xyz (refine_xyz=False) keeps its coordinates.
    spec = adp_restraint_spec(adp_mode, sigma)

    # Rigid body first. place_model puts the asymmetric unit in the data's cell, but a model from another crystal
    # form also sits differently within it: 7MJC needed a 1.58 A rmsd rigid-body correction in the Tarhan ALDH1B1
    # crystals (R_free 0.59 -> 0.28 before any macrocycle), and without it the refinement never recovered (0.56).
    if rigid_body:
        run_rigid_body(ref, spec, rigid_body_iter)

    for cycle in range(macro_cycles):
        # Re-assert the restraint configuration before every cycle. The
        # rigid-body step above rebuilds the ADP targets once per resolution
        # cutoff and resets component sigmas to their defaults, so this is load
        # bearing, not defensive. Kept in the loop rather than only after rigid
        # body so that any future step which rebuilds is covered too.
        # See apply_adp_restraints.
        apply_adp_restraints(ref, spec, f"cycle {cycle + 1}")
        if getattr(ref.scaler, "solvent", None) is not None:
            ref.scaler.solvent.update_solvent()
        ref.refine_scaler()
        if refine_xyz:
            ref.refine_xyz()
        ref.refine_adp()
        rw, rf = ref.get_rfactor()
        audit = restraint_audit(ref, spec)
        print(
            f"Cycle {cycle + 1:2d}/{macro_cycles}: Rwork={rw:.4f}  Rfree={rf:.4f}"
            + (f"  [{audit}]" if audit else ""),
            flush=True,
        )

    refined_pdb = write_model(ref, out_dir, macro_cycles, rigid_body=rigid_body,
                              refine_xyz=refine_xyz, adp_mode=adp_mode)
    refined_mtz = out_dir / "refined.mtz"
    # On anomalous data this also writes F-obs(+/-), F-model(+/-) and the
    # ANOM/PANOM difference map coefficients that peak finding runs on.
    ref.write_out_mtz(str(refined_mtz))
    # Before peak finding, so peaks.csv heights are quoted on the same scale as
    # the map anyone opens afterwards. Peak finding is z-scored, so this does not
    # move which peaks are found.
    rescale_mtz_to_absolute(refined_mtz, ref)
    print(f"wrote refined.pdb, refined.cif and refined.mtz to {out_dir}", flush=True)

    peaks_csv = None
    if anomalous:
        out_csv = out_dir / "peaks.csv"
        if find_anomalous_peaks(
            refined_mtz, refined_pdb, out_csv, z_score_cutoff
        ) is not None:
            peaks_csv = out_csv

    rw, rf = ref.get_rfactor()
    print_summary(rw, rf, peaks_csv, adp_mode=adp_mode, adp_aniso_sigma=sigma)


def print_summary(rwork, rfree, peaks_csv=None, adp_mode=None, adp_aniso_sigma=None):
    """Print the final R-factors and peak table at the end of stdout.

    Delimited so it can be recovered from a finished run's stdout.txt without
    re-reading the MTZ -- these are torchref's own numbers, not a recomputation.
    The block is written last so a plain `tail` shows it.
    """
    print(f"\n{SUMMARY_BEGIN}", flush=True)
    print(f"Rwork={rwork:.4f}", flush=True)
    print(f"Rfree={rfree:.4f}", flush=True)
    if adp_mode is not None:
        print(f"adp_mode={adp_mode}", flush=True)
    if adp_aniso_sigma is not None:
        print(f"adp_aniso_sigma={adp_aniso_sigma:g}", flush=True)
    if peaks_csv is not None and Path(peaks_csv).exists():
        print(PEAKS_BEGIN, flush=True)
        print(Path(peaks_csv).read_text().strip(), flush=True)
        print(PEAKS_END, flush=True)
    else:
        print("no anomalous peaks written", flush=True)
    print(SUMMARY_END, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description="torchref refinement worker")
    p.add_argument("--mtz", required=True, help="abismal per-epoch MTZ to refine against")
    p.add_argument("--pdb", required=True, help="starting model")
    p.add_argument("--out-dir", required=True, help="directory for refined outputs")
    p.add_argument("--device", default="cpu")
    p.add_argument("--macro-cycles", type=int, default=MACRO_CYCLES)
    p.add_argument(
        "--z-score-cutoff",
        type=float,
        default=Z_SCORE_CUTOFF,
        help="z-score cutoff for anomalous peak finding (anomalous data only)",
    )
    p.add_argument(
        "--r-free-mtz",
        default=None,
        help="MTZ supplying a fixed R-free set. Without it torchref generates a "
             "fresh random set on every run, making Rfree incomparable across "
             "epochs.",
    )
    p.add_argument(
        "--r-free-value",
        type=int,
        default=None,
        help="Integer flag value marking a FREE reflection in --r-free-mtz "
             "(phenix's test-flag value). Inferred for two-valued flag sets; "
             "required for multi-bin ones.",
    )
    p.add_argument(
        "--adp-mode",
        default="auto",
        choices=["auto", "isotropic", "anisotropic"],
        help="ADP parametrization. 'auto' (default) refines anisotropically only "
             f"with at least {ADP_ANISO_MIN_REFLECTIONS_PER_PARAMETER:g} work "
             "reflections per refined parameter, isotropically otherwise.",
    )
    p.add_argument(
        "--adp-aniso-sigma",
        type=float,
        default=ADP_ANISO_SIGMA,
        help="Sigma on SIMU's deviatoric (anisotropy) channel, the dial that "
             f"regularizes tensor shape (default {ADP_ANISO_SIGMA:g}). "
             "Isotropic runs ignore it.",
    )
    p.add_argument(
        "--no-rigid-body",
        dest="rigid_body",
        action="store_false",
        help="Skip the per-chain rigid-body step that runs before the "
             "macrocycles. On by default: it is 6 parameters per chain, so it "
             "cannot overfit, and a model from another crystal form needs it "
             "even after being moved into the data's cell (7MJC into the "
             "Tarhan ALDH1B1 crystals: a 1.58 A correction).",
    )
    p.add_argument(
        "--rigid-body-iter",
        type=int,
        default=RIGID_BODY_ITER,
        help=f"LBFGS max_iter per resolution cutoff during rigid-body "
             f"refinement (default {RIGID_BODY_ITER}). torchref's own default "
             "of 30 under-converges by its docstring.",
    )
    p.add_argument(
        "--wavelength",
        type=float,
        default=None,
        help="Experimental wavelength in Angstroms, driving the f'/f'' "
             "anomalous correction. Omitted leaves torchref's default (1.0). "
             "0 disables anomalous refinement and forces a Friedel-merged read.",
    )
    p.add_argument(
        "--fixed-xyz",
        dest="refine_xyz",
        action="store_false",
        default=True,
        help="Keep the atomic coordinates fixed and refine only scale and "
             "B-factors. Coordinates are refined by default; fix them only for "
             "a model already refined against these very data.",
    )
    p.add_argument("--refine-xyz", dest="refine_xyz", action="store_true",
                   help=argparse.SUPPRESS)  # now the default; kept for older commands
    p.add_argument(
        "--geometry-weight",
        type=float,
        default=GEOMETRY_WEIGHT,
        help=f"TorchRef's geometry group weight (default {GEOMETRY_WEIGHT:g}; "
             "torchref's own is 0.2).",
    )
    args = p.parse_args(argv)
    run(
        args.mtz,
        args.pdb,
        args.out_dir,
        device=args.device,
        macro_cycles=args.macro_cycles,
        z_score_cutoff=args.z_score_cutoff,
        r_free_mtz=args.r_free_mtz,
        r_free_value=args.r_free_value,
        wavelength=args.wavelength,
        adp_mode=args.adp_mode,
        adp_aniso_sigma=args.adp_aniso_sigma,
        rigid_body=args.rigid_body,
        rigid_body_iter=args.rigid_body_iter,
        refine_xyz=args.refine_xyz,
        geometry_weight=args.geometry_weight,
    )


if __name__ == "__main__":
    main()
