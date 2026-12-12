"""Regulators with different num_taps can be tap-controlled together (pyomo_models)."""

import pyomo.environ as pyo
import pytest

import distopf as opf
from distopf import pyomo_models
from distopf.pyomo_models.common.objectives import substation_power_objective_rule

pytestmark = pytest.mark.skipif(
    not pyo.SolverFactory("appsi_highs").available(exception_flag=False),
    reason="HiGHS not available",
)


def mixed_tap_case(head_tap: int):
    """ieee13 with the two outer regulators on 16 taps and the middle one on 32."""
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    case.bus_data["v_min"], case.bus_data["v_max"] = 0.8, 1.2
    case.reg_data["num_taps"] = [16, 32, 16]
    outer = case.reg_data.index[[0, 2]]
    for ph in "abc":
        case.reg_data.loc[outer, f"tap_{ph}"] = head_tap
    return case


def solve_lp(model) -> float:
    pyomo_models.set_objective(model, substation_power_objective_rule)
    result = pyo.SolverFactory("appsi_highs").solve(model)
    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    return pyo.value(model.objective)


def test_positions_a_regulator_does_not_have_are_fixed_to_zero():
    model = pyomo_models.create_lindist_model(
        mixed_tap_case(head_tap=0), control_regulators=True
    )
    assert max(model.tap_set) == 32
    # 16-tap regulator: positions 8..24 exist (neutral 16), the rest are fixed to 0
    for k in range(33):
        has_tap = 8 <= k <= 24
        assert model.u_reg[1, 2, "a", k, 0].fixed != has_tap
    # 32-tap regulator: every position exists
    assert not any(model.u_reg[2, 3, "a", k, 0].fixed for k in range(33))


@pytest.mark.parametrize("head_tap", [0, 5, -6])
def test_forced_taps_match_fixed_tap_solution(head_tap):
    """Forcing each regulator to its own tap gives the fixed-tap LP answer."""
    case = mixed_tap_case(head_tap)
    expected = solve_lp(pyomo_models.create_lindist_model(case))

    model = pyomo_models.create_lindist_model(case, control_regulators=True)
    neutral = max(model.tap_set) // 2
    taps = {
        (int(row.fb), int(row.tb), ph): int(getattr(row, f"tap_{ph}"))
        for row in case.reg_data.itertuples()
        for ph in "abc"
    }
    for (fb, tb, ph, k, t), u in model.u_reg.items():
        if not u.fixed:
            u.fix(1 if k == neutral + taps[fb, tb, ph] else 0)
    assert solve_lp(model) == pytest.approx(expected, rel=1e-9)


def test_free_taps_stay_inside_each_regulators_range():
    model = pyomo_models.create_lindist_model(
        mixed_tap_case(head_tap=0), control_regulators=True
    )
    solve_lp(model)
    for (fb, tb, ph, k, t), u in model.u_reg.items():
        if pyo.value(u) > 0.5:
            half = 8 if (fb, tb) in {(1, 2), (4, 5)} else 16
            assert abs(k - 16) <= half
