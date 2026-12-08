"""Inputs given as text files listing reflection files, one list per ASU with --separate."""
import os
import numpy as np
import pytest

from abismal.io.manager import DataManager, input_groups, read_file_list


def _write(path, text):
    path.write_text(text)
    return str(path)


def test_a_list_skips_blanks_and_comments_and_resolves_relative_paths(tmp_path):
    (tmp_path / "data").mkdir()
    lst = _write(tmp_path / "data" / "files.txt",
                 "# apo\n\nrun_1.stream\n  sub/run_2.stream  \n/abs/run_3.stream\n")
    assert read_file_list(lst) == [
        str(tmp_path / "data" / "run_1.stream"),
        str(tmp_path / "data" / "sub" / "run_2.stream"),
        "/abs/run_3.stream",
    ]


def test_a_list_of_lists_is_refused(tmp_path):
    lst = _write(tmp_path / "files.txt", "a.stream\nother.txt\n")
    with pytest.raises(ValueError, match="line 2.*not a reflection file"):
        read_file_list(lst)


def test_an_empty_list_is_refused(tmp_path):
    lst = _write(tmp_path / "files.txt", "# nothing yet\n\n")
    with pytest.raises(ValueError, match="lists no reflection files"):
        read_file_list(lst)


def test_bare_files_group_as_separate_always_did():
    assert input_groups(["a.stream", "b.stream"]) == [["a.stream", "b.stream"]]
    assert input_groups(["a.stream", "b.stream"], separate=True) == [["a.stream"], ["b.stream"]]
    dials = ["a.expt", "b.expt", "a.refl", "b.refl"]
    assert input_groups(dials) == [dials]
    assert input_groups(dials, separate=True) == [["a.expt", "a.refl"], ["b.expt", "b.refl"]]


def test_each_list_is_one_group_with_or_without_separate(tmp_path):
    one = _write(tmp_path / "one.txt", "a.expt\na.refl\nb.expt\nb.refl\n")
    two = _write(tmp_path / "two.lst", "c.expt\nc.refl\n")
    expected = [[str(tmp_path / f) for f in ("a.expt", "a.refl", "b.expt", "b.refl")],
                [str(tmp_path / f) for f in ("c.expt", "c.refl")]]
    assert input_groups([one, two]) == expected
    assert input_groups([one, two], separate=True) == expected


def test_lists_and_bare_files_do_not_mix(tmp_path):
    lst = _write(tmp_path / "files.txt", "a.stream\n")
    with pytest.raises(ValueError, match="not both"):
        input_groups([lst, "b.stream"], separate=True)


def _manager(inputs, separate, **kw):
    kw = dict(dmin=4., num_cpus=1, separate=separate, wavelength=1., batch_size=1) | kw
    return DataManager(inputs, **kw)


def _images_per_asu(dm):
    train, _ = dm.get_train_test_splits()
    counts = {}
    for batch in train:
        for a in np.unique(np.asarray(batch.asu_id)):
            counts[int(a)] = counts.get(int(a), 0) + batch.num_images
    return counts


def _fixture_lists(fmt, tmp_path, stills_expt, stills_refl, stills_stream, conventional_mtz):
    """Two lists (in a subdirectory, naming the files by relative path) and the same files given bare."""
    if fmt == "dials":
        pytest.importorskip("dxtbx")
        files = [stills_expt, stills_refl]
    elif fmt == "stream":
        files = [stills_stream]
    else:
        files = [conventional_mtz]
    d = tmp_path / "lists"
    d.mkdir()
    rel = [os.path.relpath(f, d) for f in files]
    first = _write(d / "first.txt", "\n".join(rel) + "\n")
    second = _write(d / "second.txt", "# the same data again\n" + "\n".join(rel) + "\n")
    return [first, second], files + files


@pytest.mark.parametrize("fmt", ["mtz", "stream", "dials"])
@pytest.mark.timeout(120)
def test_each_list_is_an_asu_with_separate(fmt, tmp_path, stills_expt, stills_refl, stills_stream,
                                           conventional_mtz):
    lists, bare = _fixture_lists(fmt, tmp_path, stills_expt, stills_refl, stills_stream, conventional_mtz)
    kw = {"spacegroup": "P 43 21 2"} if fmt == "stream" else {}

    one = _images_per_asu(_manager(lists[:1], True, **kw))
    dm = _manager(lists, True, **kw)
    both = _images_per_asu(dm)
    assert dm.num_asus == 2
    assert both == {0: one[0], 1: one[0]}

    # Without --separate the lists are one ASU, the same images as the files given bare.
    dm = _manager(lists, False, **kw)
    merged = _images_per_asu(dm)
    assert dm.num_asus == 1
    assert merged == _images_per_asu(_manager(bare, False, **kw)) == {0: 2 * one[0]}
