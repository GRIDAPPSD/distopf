"""reg_start_tap_limit: a tap window around the current taps, also for one step."""

import pyomo.environ as pyo
import pytest

import distopf as opf
from distopf import pyomo_models
from distopf.pyomo_models.common.objectives import substation_power_objective_rule

pytestmark = pytest.mark.skipif(
    not pyo.SolverFactory("appsi_highs").available(exception_flag=False),
    reason="HiGHS not available",
)


def case_with_start_taps(start_tap: int):
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    case.bus_data["v_min"], case.bus_data["v_max"] = 0.8, 1.2
    for ph in "abc":
        case.reg_data[f"tap_{ph}"] = start_tap
    return case


def solve(case, **options):
    model = pyomo_models.create_lindist_model(case, control_regulators=True, **options)
    pyomo_models.set_objective(model, substation_power_objective_rule)
    result = pyo.SolverFactory("appsi_highs").solve(model)
    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    return model


def selected_taps(model):
    """Chosen tap position (relative to neutral) per regulator phase and time."""
    neutral = max(model.tap_set) // 2
    return {
        (fb, tb, ph, t): k - neutral
        for (fb, tb, ph, k, t), u in model.u_reg.items()
        if pyo.value(u) > 0.5
    }


def test_taps_stay_within_the_window_around_the_start_tap():
    case = case_with_start_taps(0)
    free = selected_taps(solve(case))
    assert max(abs(tap) for tap in free.values()) > 2  # the window will bind

    windowed = selected_taps(solve(case, reg_start_tap_limit=2))
    assert all(abs(tap) <= 2 for tap in windowed.values())


def test_window_is_centred_on_the_start_tap_not_on_neutral():
    case = case_with_start_taps(6)
    windowed = selected_taps(solve(case, reg_start_tap_limit=1))
    assert all(5 <= tap <= 7 for tap in windowed.values())


def test_tap_change_limit_alone_leaves_the_first_step_free():
    """reg_tap_change_limit must not change meaning for existing users."""
    case = case_with_start_taps(0)
    free = selected_taps(solve(case))
    limited = selected_taps(solve(case, reg_tap_change_limit=0))
    assert limited == free


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_invalid_window_raises(bad):
    case = case_with_start_taps(0)
    with pytest.raises(ValueError, match="reg_start_tap_limit"):
        pyomo_models.create_lindist_model(
            case, control_regulators=True, reg_start_tap_limit=bad
        )
