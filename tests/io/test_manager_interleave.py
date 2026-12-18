"""With --separate, the ASUs' images are interleaved in proportion to their inputs' sizes, not one input after another."""
import numpy as np
from abismal.io.manager import interleave, DataManager


def test_interleave_follows_the_weights():
    out = list(interleave([iter("a" * 6), iter("b" * 3)], [2, 1]))
    assert sorted(out) == sorted("a" * 6 + "b" * 3)
    # never more than one element away from the 2:1 share
    na = np.cumsum([c == "a" for c in out]); nb = np.cumsum([c == "b" for c in out])
    assert np.all(np.abs(na - 2 * nb) <= 2)


def test_interleave_carries_on_when_one_runs_out():
    assert list(interleave([iter([1, 2]), iter([3, 4, 5, 6])], [1, 1])) == [1, 3, 2, 4, 5, 6]


def test_separate_streams_are_interleaved(tmp_path):
    import shutil, os
    from os.path import abspath, dirname, join
    src = abspath(join(dirname(__file__), "..", "data", "crystfel.stream"))
    a, b = tmp_path / "a.stream", tmp_path / "b.stream"
    shutil.copy(src, a); shutil.copy(src, b)
    dm = DataManager([str(a), str(b)], dmin=4., separate=True, wavelength=1., spacegroup="P 1", num_cpus=1)
    asu = [int(r[0][0]) for r in dm.get_dataset()]
    assert sorted(asu) == [0] * (len(asu) // 2) + [1] * (len(asu) // 2)
    assert asu[:2] in ([0, 1], [1, 0])
