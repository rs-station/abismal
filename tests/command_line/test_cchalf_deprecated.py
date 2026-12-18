"""abismal.cchalf is deprecated in favour of the per-epoch CC1/2 tables; it must say so before doing anything."""
import pytest
from abismal.command_line import cchalf


def test_cchalf_warns_that_it_is_deprecated(tmp_path):
    with pytest.warns(FutureWarning, match="abismal.plot_cchalf"):
        with pytest.raises(SystemExit):
            cchalf.main([str(tmp_path / "missing.pt")])
