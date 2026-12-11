"""BranchFlow must reproduce an exact power flow on a balanced line.

The voltage drop is v_j = v_i - 2 Re[S z*] + |Z I|^2 with sending-end flows.
With the |Z I|^2 terms subtracted instead (the old sign error) the voltages
were 3.9e-3 pu off FBS; with the right sign they agree to ~3e-8. On a balanced
line the BranchFlow model's fixed 120-degree voltage angles are exact, so any
error left here is a formulation bug, not an approximation.
"""

import pyomo.environ as pyo
import pytest

from distopf import CASES_DIR, Case
from distopf.dss_importer.dss_to_csv_converter import DSSToCSVConverter

PHASES = ["a", "b", "c"]

pytestmark = pytest.mark.skipif(
    not pyo.SolverFactory("ipopt").available(exception_flag=False),
    reason="ipopt not available",
)


@pytest.fixture(scope="module")
def balanced_line() -> Case:
    conv = DSSToCSVConverter(CASES_DIR / "dss" / "test_line" / "main.dss")
    case = Case(
        conv.branch_data, conv.bus_data, conv.gen_data, conv.cap_data, conv.reg_data
    )
    case.bus_data["v_min"], case.bus_data["v_max"] = 0.5, 1.5
    return case


def _max_difference(result, reference, frame: str, key: str) -> float:
    ours = getattr(result, frame).set_index(key)[PHASES]
    theirs = getattr(reference, frame).set_index(key)[PHASES]
    return float((ours - theirs).abs().max().max())


def test_branchflow_matches_fbs_on_a_balanced_line(balanced_line):
    fbs = balanced_line.run_pf()
    result = balanced_line.run_opf(
        "loss_min", wrapper="pyomo", formulation="branchflow"
    )

    assert _max_difference(result, fbs, "voltages", "id") < 1e-6
    assert _max_difference(result, fbs, "active_power_flows", "tb") < 1e-5
    assert _max_difference(result, fbs, "reactive_power_flows", "tb") < 1e-5
