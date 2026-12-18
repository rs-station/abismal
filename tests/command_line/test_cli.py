"""
End to end tests for abismal using a limited feature set
"""
import gemmi #this is necessary for some baffling dependency reason
import reciprocalspaceship as rs
import numpy as np
from abismal.saving import load_model
from abismal.command_line.abismal import main as abismal_main
from abismal.command_line.cchalf import main as cchalf_main
import pytest
from os.path import exists
from os import chdir, getcwd
from glob import glob
from tempfile import TemporaryDirectory



base_flags = (
    "--dmin=5.0",
    "--epochs=2",
    "--batch-size=3",
    "--d-model=4",
    "--layers=2",
    "--shuffle-buffer-size=10",
    "--steps-per-epoch=10",
    "--num-cpus=1",
)

def run_abismal(flags, files, additional_asserts=()):
    # Restore the working directory afterwards. TemporaryDirectory deletes the tree on
    # exit, so leaving the process chdir'd into it leaves cwd pointing at a directory
    # that no longer exists -- every later test that touches a relative path or scans
    # the cwd then fails with a bare FileNotFoundError, a long way from the cause.
    original_cwd = getcwd()
    try:
        _run_abismal(flags, files, additional_asserts)
    finally:
        chdir(original_cwd)


def _run_abismal(flags, files, additional_asserts=()):
    with TemporaryDirectory() as output_dir:
        chdir(output_dir)
        flags = ' ' + ' '.join(flags) + ' ' 
        args = flags + f' -o ./ '
        args += ' '.join(files)
        abismal_main(args.split())

        assert exists('asu_0_epoch_1.mtz')
        assert exists('asu_0_epoch_2.mtz')
        assert exists('epoch_0.pt')
        assert exists('epoch_1.pt')
        assert exists('epoch_2.pt')
        assert exists('history.csv')
        for add in additional_asserts:
            assert add()

        load_model("epoch_0.pt")
        load_model("epoch_1.pt")
        load_model("epoch_2.pt")

        rs.read_mtz("asu_0_epoch_1.mtz")
        rs.read_mtz("asu_0_epoch_2.mtz")

        args = " epoch_2.pt --sf-init epoch_0.pt "
        cchalf_main(args.split())
        assert exists('abismal_xval.mtz')
        assert_cchalf_optimized()


def assert_cchalf_optimized():
    """
    The half-dataset structure factors must actually move during abismal.cchalf.

    cchalf freezes everything but the surrogate posterior. A freeze that caught
    the posterior too would still run to completion and still write every mtz,
    so only the *values* betray it: the per-epoch files would come out
    byte-identical. Compare them. (This happened under tf_keras, which gated a
    layer's trainable weights on its parent.)
    """
    def read(path):
        # An asu with nothing `seen` in this half writes a zero-row mtz, which
        # gemmi refuses to read back. At test scale that is routine (--separate
        # gives six asus ten steps to be observed in), and it is not the failure
        # this assertion is looking for, so pass over those.
        try:
            ds = rs.read_mtz(path)
        except RuntimeError:
            return None
        return ds if len(ds) > 0 else None

    compared = 0
    for first_path in sorted(glob('half_*/asu_*_epoch_1.mtz')):
        first = read(first_path)
        last = read(first_path.replace('_epoch_1.mtz', '_epoch_2.mtz'))
        if first is None or last is None:
            continue

        # `seen` only ever grows, so epoch 2 covers at least epoch 1's reflections.
        shared = first.index.intersection(last.index)
        # Posterior type and anomalous flag decide whether the columns are F, I or
        # F(+)/F(-), so take every float column rather than naming one.
        keys = [k for k in first.columns if k in last.columns
                and np.issubdtype(first[k].to_numpy().dtype, np.floating)]
        if len(shared) == 0 or len(keys) == 0:
            continue

        compared += 1
        before = np.concatenate([first.loc[shared][k].to_numpy('float32') for k in keys])
        after = np.concatenate([last.loc[shared][k].to_numpy('float32') for k in keys])
        assert not np.array_equal(before, after), (
            f"{first_path}: structure factors are unchanged after an epoch of "
            f"cchalf; the surrogate posterior is not being optimized"
        )

    assert compared > 0, "no half-dataset mtz pair had reflections to compare"


def test_mtz(conventional_mtz):
    flags = base_flags
    files = [
        conventional_mtz,
    ]
    run_abismal(
        flags,
        files,
    )

def test_dials(stills_expt, stills_refl):
    pytest.importorskip("dxtbx", reason="reading .expt/.refl files needs DIALS")
    flags = base_flags
    files = [
        stills_expt,
        stills_refl,
    ]
    run_abismal(
        flags,
        files,
    )

def test_stream(stills_stream):
    flags = base_flags + ("--space-group=P43212",)
    files = [
        stills_stream,
    ]
    run_abismal(
        flags,
        files,
    )


@pytest.mark.parametrize(
    ('kind', 'distribution'), (
        ('structure_factor', 'foldednormal'),
        ('structure_factor', 'rice'),
        ('structure_factor', 'nakagami'),
        pytest.param('structure_factor', 'gamma', marks=pytest.mark.xfail(reason='Not implemented')),
        ('intensity', 'foldednormal'),
        pytest.param('intensity', 'rice', marks=pytest.mark.xfail(reason='Not implemented')),
        ('intensity', 'gamma'),
        pytest.param('intensity', 'nakagami', marks=pytest.mark.xfail(reason='Not implemented')),
    )
)
def test_posteriors(conventional_mtz, kind, distribution):
    flags = base_flags  + (
        f"--posterior-type={kind}",
        f"--posterior-distribution={distribution}"
    )
    files = [
        conventional_mtz,
    ]
    run_abismal(
        flags,
        files,
    )


def test_separate(conventional_mtz):
    flags = base_flags + ('--separate',)
    files = [
        conventional_mtz,
        conventional_mtz,
        conventional_mtz,
    ]
    additional_asserts = (
        lambda : exists('asu_1_epoch_1.mtz'),
        lambda : exists('asu_2_epoch_1.mtz'),
        lambda : not exists('asu_3_epoch_1.mtz'),
    )
    run_abismal(
        flags,
        files,
        additional_asserts
    )


def test_plain_feed_forward_layers(conventional_mtz):
    """Gated (GLU) layers are the default; --no-gated still trains."""
    flags = base_flags + ('--no-gated', '--pre-activation', 'relu', '--activation', 'relu')
    files = [
        conventional_mtz,
    ]
    run_abismal(
        flags,
        files,
    )


def test_separate_lists(conventional_mtz, tmp_path):
    """Text files listing the inputs, one ASU per list with --separate."""
    lists = []
    for name in ("apo.txt", "soak.txt"):
        p = tmp_path / name
        p.write_text(f"# {name}\n{conventional_mtz}\n")
        lists.append(str(p))
    run_abismal(
        base_flags + ('--separate',),
        lists,
        (lambda: exists('asu_1_epoch_1.mtz'), lambda: not exists('asu_2_epoch_1.mtz')),
    )


def test_two_stage_frozen_scales(conventional_mtz, tmp_path):
    """
    Merge without --anomalous, then merge again with --anomalous from that scale model, frozen
    (--scale-init-file + --freeze-scales). The second run must keep the first run's scale network and its
    input standardization exactly: the network is meaningless on inputs standardized any other way, and
    re-estimating the moments in the second run's first epoch would shift them under a frozen network.
    """
    import torch

    def state(path):
        return torch.load(path, map_location="cpu", weights_only=False)["state_dict"]

    stage1, stage2 = tmp_path / "stage1", tmp_path / "stage2"
    abismal_main([*base_flags, "-o", str(stage1), conventional_mtz])
    abismal_main([*base_flags, "--anomalous", "--scale-init-file", str(stage1 / "epoch_2.pt"), "--freeze-scales",
                  "-o", str(stage2), conventional_mtz])

    pretrained = state(stage1 / "epoch_2.pt")
    for epoch in (1, 2):
        merged = state(stage2 / f"epoch_{epoch}.pt")
        kept = [k for k in pretrained if k.startswith(("scale_model.", "standardize_"))]
        assert kept, "the checkpoint has no scale model or standardization to compare"
        for k in kept:
            assert torch.equal(merged[k], pretrained[k]), f"{k} changed in stage 2, epoch {epoch}"
        # and the structure factors were fit anomalously: the posterior's per-reflection tensors are bigger
        post = [k for k in merged if k.startswith("surrogate_posterior.") and k in pretrained]
        assert any(merged[k].shape != pretrained[k].shape for k in post)
