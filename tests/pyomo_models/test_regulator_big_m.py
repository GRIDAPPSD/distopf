"""The regulator tap big-M must not cut off any feasible tap setting (pyomo_models)."""

import pyomo.environ as pyo
import pytest

import distopf as opf
from distopf import pyomo_models
from distopf.pyomo_models.common.objectives import substation_power_objective_rule

pytestmark = pytest.mark.skipif(
    not pyo.SolverFactory("appsi_highs").available(exception_flag=False),
    reason="HiGHS not available",
)


def solve_lp(model) -> float:
    pyomo_models.set_objective(model, substation_power_objective_rule)
    result = pyo.SolverFactory("appsi_highs").solve(model)
    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    return pyo.value(model.objective)


@pytest.mark.parametrize("shift", [0, 3, -4])
def test_big_m_keeps_every_fixed_tap_solution(shift):
    """Forcing the MILP to a tap setting gives the same answer as the fixed-tap LP.

    The limits are hard but generous (0.8-1.2 pu) so that the shifted tap
    settings stay feasible and the unselected taps see large gaps.
    """
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    case.bus_data["v_min"], case.bus_data["v_max"] = 0.8, 1.2
    for ph in "abc":
        case.reg_data[f"tap_{ph}"] = case.reg_data[f"tap_{ph}"] + shift
    fixed = pyomo_models.create_lindist_model(case)
    expected = solve_lp(fixed)

    model = pyomo_models.create_lindist_model(case, control_regulators=True)
    neutral = max(model.tap_set) // 2
    taps = {
        (int(row.fb), int(row.tb), ph): int(getattr(row, f"tap_{ph}"))
        for row in case.reg_data.itertuples()
        for ph in "abc"
    }
    for (fb, tb, ph, k, t), u in model.u_reg.items():
        u.fix(1 if k == neutral + taps[fb, tb, ph] else 0)
    assert solve_lp(model) == pytest.approx(expected, rel=1e-9)
    for (bus, ph, t), v2 in fixed.v2.items():
        assert pyo.value(model.v2[bus, ph, t]) == pytest.approx(pyo.value(v2), abs=1e-9)
