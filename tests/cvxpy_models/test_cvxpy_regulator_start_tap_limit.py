"""reg_start_tap_limit in cvxpy_models vs pyomo_models (ieee13, HiGHS).

Mirror of ``tests/pyomo_models/test_regulator_start_tap_limit.py``.
"""

import pyomo.environ as pyo
import pytest

import distopf as opf
from distopf import cvxpy_models as cvx
from distopf import pyomo_models
from distopf.cvxpy_models.common import objectives as cvx_obj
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


def solve_pyomo(case, **options):
    model = pyomo_models.create_lindist_model(case, control_regulators=True, **options)
    pyomo_models.set_objective(model, substation_power_objective_rule)
    result = pyomo_models.solve(model, solver="appsi_highs", duals=False)
    return model, result


def solve_cvxpy(case, **options):
    model = cvx.create_lindist_model(case, control_regulators=True, **options)
    cvx.set_objective(model, cvx_obj.substation_power_objective_rule)
    result = cvx.solve(model, solver="HIGHS")
    return model, result


def selected_taps_cvxpy(model):
    """Chosen tap position (relative to neutral) per regulator phase and time."""
    neutral = max(model.tap_set) // 2
    return {
        (fb, tb, ph, t): k - neutral
        for (fb, tb, ph, k, t), u in model.u_reg.items()
        if u.value is not None and u.value > 0.5
    }


def pyomo_constraint_names(model):
    return {c.local_name for c in model.component_objects(pyo.Constraint, active=True)}


@pytest.mark.parametrize("start_tap", [0, 6])
def test_structure_matches_pyomo(start_tap):
    case = case_with_start_taps(start_tap)
    pm = pyomo_models.create_lindist_model(
        case, control_regulators=True, reg_start_tap_limit=1
    )
    cm = cvx.create_lindist_model(case, control_regulators=True, reg_start_tap_limit=1)
    names = {"reg_start_tap_upper", "reg_start_tap_lower"}
    assert names <= set(cm.constraint_names)
    assert names <= pyomo_constraint_names(pm)
    for name in names:
        pyomo_keys = {
            (k if isinstance(k, tuple) else (k,)) for k in getattr(pm, name).keys()
        }
        cvxpy_keys = {(k if isinstance(k, tuple) else (k,)) for k in getattr(cm, name)}
        assert cvxpy_keys == pyomo_keys, name


@pytest.mark.parametrize("start_tap", [0, 6])
def test_start_tap_window_binds_and_objective_matches_pyomo(start_tap):
    case = case_with_start_taps(start_tap)
    free_model, free = solve_cvxpy(case)
    # Without the window some regulator leaves [start - 1, start + 1].
    free_taps = selected_taps_cvxpy(free_model)
    assert any(abs(tap - start_tap) > 1 for tap in free_taps.values())

    _, pres = solve_pyomo(case, reg_start_tap_limit=1)
    cm, cres = solve_cvxpy(case, reg_start_tap_limit=1)

    assert cres.objective_value == pytest.approx(
        pres.objective_value, abs=1e-4, rel=1e-4
    )
    assert cres.objective_value >= free.objective_value - 1e-6

    # Windowed taps stay inside the window and sit on its edge (binding).
    taps = selected_taps_cvxpy(cm)
    assert all(start_tap - 1 <= tap <= start_tap + 1 for tap in taps.values())
    assert any(tap in (start_tap - 1, start_tap + 1) for tap in taps.values())


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_invalid_window_raises(bad):
    case = case_with_start_taps(0)
    with pytest.raises(
        ValueError, match="reg_start_tap_limit must be a nonnegative integer"
    ):
        cvx.create_lindist_model(case, control_regulators=True, reg_start_tap_limit=bad)
