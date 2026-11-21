"""The GAD converter refuses meshed networks and can open tie switches first."""

import pandas as pd
import pytest

from distopf import CASES_DIR
from distopf.dss_importer.gad_dss_to_csv_converter import GadDSSToCSVConverter
from distopf.gad_models import create_lindist_model
from distopf.utils.topology import require_radial

IEEE123 = CASES_DIR / "dss" / "ieee123_30der" / "IEEE123Master.dss"
IEEE123_TIES = ("Line.sw7", "Line.sw8")


def branches(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["fb", "tb", "from_name", "to_name", "name", "status"])


def test_radial_branches_pass():
    require_radial(branches([(1, 2, "a", "b", "l1", ""), (2, 3, "b", "c", "l2", "")]))


def test_loop_names_the_closing_branch():
    triangle = branches(
        [
            (1, 2, "a", "b", "l1", "CLOSED"),
            (2, 3, "b", "c", "l2", "CLOSED"),
            (1, 3, "a", "c", "sw1", "CLOSED"),
        ]
    )
    with pytest.raises(ValueError, match=r"1 loop.*sw1 \(a -> c\)"):
        require_radial(triangle)


def test_open_branches_do_not_close_loops():
    triangle = branches(
        [
            (1, 2, "a", "b", "l1", "CLOSED"),
            (2, 3, "b", "c", "l2", "CLOSED"),
            (1, 3, "a", "c", "sw1", "OPEN"),
        ]
    )
    require_radial(triangle)


def test_converter_rejects_closed_tie_switches():
    with pytest.raises(ValueError, match="2 loop.*open_lines"):
        GadDSSToCSVConverter(IEEE123, schedule_steps=1)


def test_converter_opens_lines_before_converting():
    conv = GadDSSToCSVConverter(IEEE123, schedule_steps=1, open_lines=IEEE123_TIES)
    branch = conv.branch_data
    opened = branch.loc[branch.name.isin(["sw7", "sw8"])]
    assert set(opened.status) == {"OPEN"}
    closed = branch.loc[branch.status != "OPEN"]
    assert len(closed) == len(conv.bus_data) - 1

    # gad_models leaves the open switches out of the network, as Case does.
    model = create_lindist_model(conv.to_gad_case())
    open_pairs = set(zip(opened.fb, opened.tb))
    assert not open_pairs & set(model.branch_set)
    assert len(model.branch_set) == len(closed)
