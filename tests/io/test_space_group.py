"""Where the merging space group comes from, and the warning for merging in P 1."""
import gemmi
import pytest
import reciprocalspaceship as rs
from abismal.io.manager import DataManager, low_symmetry_warning, reference_spacegroup


def test_streams_without_a_space_group_are_refused(stills_stream):
    dm = DataManager([stills_stream], dmin=4., num_cpus=1, wavelength=1.)
    with pytest.raises(ValueError, match="--space-group"):
        dm.get_dataset()


def test_a_stream_merges_in_the_given_space_group(stills_stream):
    dm = DataManager([stills_stream], dmin=4., num_cpus=1, wavelength=1., spacegroup='P 43 21 2')
    dm.get_dataset()
    assert dm.spacegroup.xhm() == 'P 43 21 2'


def test_the_reference_mtz_supplies_the_space_group(conventional_mtz, tmp_path):
    ref = rs.read_mtz(conventional_mtz)
    ref.spacegroup = gemmi.SpaceGroup('P 32 2 1')
    path = tmp_path / 'ref.mtz'
    ref.write_mtz(str(path))
    assert reference_spacegroup(path) == 'P 32 2 1'
    assert reference_spacegroup(None) is None
    from abismal.command_line.parser import parser
    args = parser.parse_args([conventional_mtz, '-d', '4', '--reference-mtz', str(path)])
    assert DataManager.from_parser(args).spacegroup.xhm() == 'P 32 2 1'
    # An explicit --space-group wins.
    args = parser.parse_args([conventional_mtz, '-d', '4', '--reference-mtz', str(path), '--space-group', 'P 31 2 1'])
    assert DataManager.from_parser(args).spacegroup.xhm() == 'P 31 2 1'


@pytest.mark.parametrize('sg, warns', [('P 1', True), ('P -1', True), ('P 32 2 1', False), ('P 3', False)])
def test_merging_in_p1_on_a_hexagonal_lattice_warns(sg, warns):
    cell = gemmi.UnitCell(80., 80., 100., 90., 90., 120.)
    message = low_symmetry_warning(cell, gemmi.SpaceGroup(sg))
    assert (message is not None) == warns
    if warns and sg == 'P 1':
        assert '12 indexing settings' in message


def test_a_triclinic_lattice_in_p1_does_not_warn():
    assert low_symmetry_warning(gemmi.UnitCell(50., 60., 70., 80., 85., 95.), gemmi.SpaceGroup('P 1')) is None
