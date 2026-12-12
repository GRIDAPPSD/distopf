"""A built Pyomo model can be updated in place and re-solved (multi-step apps).

Updating the per-step Params of a built model must give the same answer as
rebuilding the model from the modified case data.
"""

import pyomo.environ as pyo
import pytest

import distopf as opf
from distopf import pyomo_models
from distopf.pyomo_models.common.objectives import substation_power_objective_rule

pytestmark = pytest.mark.skipif(
    not pyo.SolverFactory("appsi_highs").available(exception_flag=False),
    reason="HiGHS not available",
)

LOAD_SCALE = 1.05
GEN_SCALE = 0.7
BAT_P_TOTAL = 0.2  # fixed battery P in Q mode; the case P is 0


def make_case(modified: bool):
    """ieee123_bat with generators and batteries in Q mode, optionally modified."""
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_bat")
    case.modify(gen_control="Q", bat_control="Q")
    for phase in "abc":  # let the rating, not q_min/q_max, limit Q
        case.gen_data[f"q_{phase}_max"] = case.gen_data[f"s_{phase}_max"]
        case.gen_data[f"q_{phase}_min"] = -case.gen_data[f"s_{phase}_max"]
    if modified:
        for column in ("pl_a", "pl_b", "pl_c", "ql_a", "ql_b", "ql_c"):
            case.bus_data[column] *= LOAD_SCALE
        for column in ("p_a", "p_b", "p_c"):
            case.gen_data[column] *= GEN_SCALE
        case.bat_data["p"] = BAT_P_TOTAL
    return case


def solve(model, solver) -> float:
    result = solver.solve(model)
    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    return pyo.value(model.objective)


def update_state_in_place(model) -> None:
    for key in model.p_load_nom:
        model.p_load_nom[key] = pyo.value(model.p_load_nom[key]) * LOAD_SCALE
    for key in model.q_load_nom:
        model.q_load_nom[key] = pyo.value(model.q_load_nom[key]) * LOAD_SCALE
    for key in model.gen_p_available:
        model.gen_p_available[key] = pyo.value(model.gen_p_available[key]) * GEN_SCALE
    for device, phase, time in model.p_bat_nom:
        n_phases = len(model.bat_phases_by_device[device])
        model.p_bat_nom[device, phase, time] = BAT_P_TOTAL / n_phases


def test_update_in_place_matches_rebuild():
    rebuilt = pyomo_models.create_lindist_model(make_case(modified=True))
    pyomo_models.set_objective(rebuilt, substation_power_objective_rule)
    expected = solve(rebuilt, pyo.SolverFactory("appsi_highs"))

    model = pyomo_models.create_lindist_model(make_case(modified=False))
    pyomo_models.set_objective(model, substation_power_objective_rule)
    solver = pyo.SolverFactory("appsi_highs")  # persistent: picks up Param changes
    before = solve(model, solver)
    update_state_in_place(model)
    after = solve(model, solver)

    assert after != pytest.approx(before, rel=1e-6)  # the update changed something
    assert after == pytest.approx(expected, rel=1e-9)
    for key, var in rebuilt.v2.items():
        assert pyo.value(model.v2[key]) == pytest.approx(pyo.value(var), abs=1e-9)


def test_q_mode_limit_follows_available_power():
    model = pyomo_models.create_lindist_model(make_case(modified=False))
    device, phase = next(iter(model.gen_device_phase_set))
    key = (device, phase, 0)
    rating = pyo.value(model.gen_s_max[device, phase])
    before = pyo.value(model.gen_q_limits[key].upper)

    model.gen_p_available[key] = 0.9 * rating

    after = pyo.value(model.gen_q_limits[key].upper)
    assert after == pytest.approx((1 - 0.81) ** 0.5 * rating)
    assert after < before


def test_q_mode_limit_is_zero_when_p_exceeds_rating():
    model = pyomo_models.create_lindist_model(make_case(modified=False))
    device, phase = next(iter(model.gen_device_phase_set))
    key = (device, phase, 0)
    model.gen_p_available[key] = 2 * pyo.value(model.gen_s_max[device, phase])

    assert pyo.value(model.gen_q_limits[key].upper) == 0
