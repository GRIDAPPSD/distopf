"""BranchFlow voltage drop and power flow against FBS, balanced and unbalanced.

The voltage drop is v_j = v_i - 2 Re[S z*] + |Z I|^2 with sending-end flows.
With the |Z I|^2 terms subtracted instead (the old sign error) the voltages
were 3.9e-3 pu off FBS; with the right sign they agree to ~3e-8. On a balanced
line the BranchFlow model's fixed 120-degree voltage angles are exact, so any
error left here is a formulation bug, not an approximation.

On an unbalanced line the 120-degree assumption is only approximate, so the
voltages keep an error of ~3.6e-3 pu (bound 6e-3). The branch flows do not
depend on it: they match FBS to ~1e-6 pu, against ~1e-3 pu with the old sign
(voltages 1.2e-2 pu), so the flow bound is the sharp check of the |Z I|^2 and
mutual-impedance terms. Measured 2026-12-10.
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


def _test_line_case() -> Case:
    conv = DSSToCSVConverter(CASES_DIR / "dss" / "test_line" / "main.dss")
    case = Case(
        conv.branch_data, conv.bus_data, conv.gen_data, conv.cap_data, conv.reg_data
    )
    case.bus_data["v_min"], case.bus_data["v_max"] = 0.5, 1.5
    return case


@pytest.fixture(scope="module")
def balanced_line() -> Case:
    return _test_line_case()


@pytest.fixture(scope="module")
def unbalanced_line() -> Case:
    """Phase loads scaled 1.6/0.5/1.0 (P) and 0.5/1.5/1.0 (Q), unequal line impedance."""
    case = _test_line_case()
    for phase, p_scale, q_scale in zip(PHASES, (1.6, 0.5, 1.0), (0.5, 1.5, 1.0)):
        case.bus_data[f"pl_{phase}"] *= p_scale
        case.bus_data[f"ql_{phase}"] *= q_scale
    case.branch_data["r_aa"] *= 1.5
    case.branch_data["x_cc"] *= 0.6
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


def test_branchflow_on_an_unbalanced_line(unbalanced_line):
    """Mutual impedances and unequal phase currents: flows exact, voltages ~3.6e-3."""
    fbs = unbalanced_line.run_pf()
    result = unbalanced_line.run_opf(
        "loss_min", wrapper="pyomo", formulation="branchflow"
    )

    # the loads really are unbalanced: bus 3 phase voltages differ by > 5 %
    bus_3 = fbs.voltages.set_index("id").loc[3, PHASES].astype(float)
    assert bus_3.max() - bus_3.min() > 0.05
    assert _max_difference(result, fbs, "voltages", "id") < 6e-3
    assert _max_difference(result, fbs, "active_power_flows", "tb") < 1e-5
    assert _max_difference(result, fbs, "reactive_power_flows", "tb") < 1e-5
