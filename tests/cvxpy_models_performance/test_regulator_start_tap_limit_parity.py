"""reg_start_tap_limit in cvxpy_models_performance vs cvxpy_models (ieee13, HiGHS).

Mirror of ``tests/cvxpy_models/test_cvxpy_regulator_start_tap_limit.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

import distopf as opf
from distopf import cvxpy_models as scalar
from distopf import cvxpy_models_performance as perf
from distopf.cvxpy_models.common import objectives as sobj
from distopf.cvxpy_models_performance.common import objectives as pobj

NAMES = {"reg_start_tap_upper", "reg_start_tap_lower"}


def case_with_start_taps(start_tap: int, **kwargs):
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13", **kwargs)
    case.bus_data["v_min"], case.bus_data["v_max"] = 0.8, 1.2
    for ph in "abc":
        case.reg_data[f"tap_{ph}"] = start_tap
    return case


def solve_scalar(case, **options):
    model = scalar.create_lindist_model(case, control_regulators=True, **options)
    scalar.set_objective(model, sobj.substation_power_objective_rule)
    return model, scalar.solve(model, solver="HIGHS")


def solve_perf(case, **options):
    model = perf.create_lindist_model(case, control_regulators=True, **options)
    perf.set_objective(model, pobj.substation_power_objective_rule)
    return model, perf.solve(model, solver="HIGHS")


def selected_taps(model):
    """Chosen tap position relative to neutral, shape (n_reg_phase, n_steps)."""
    return model.u_reg.value.argmax(axis=1) - model.reg_neutral_tap


@pytest.mark.parametrize("start_tap", [0, 6])
def test_structure_matches_scalar(start_tap):
    case = case_with_start_taps(start_tap)
    sm = scalar.create_lindist_model(
        case, control_regulators=True, reg_start_tap_limit=1
    )
    pm = perf.create_lindist_model(case, control_regulators=True, reg_start_tap_limit=1)
    assert NAMES <= set(pm.constraint_names)
    assert set(sm.constraint_names) == set(pm.constraint_names)
    assert set(sm.var_names) == set(pm.var_names)
    for name in NAMES:
        scalar_keys = {
            key if isinstance(key, tuple) else (key,) for key in getattr(sm, name)
        }
        assert list(getattr(pm, name).rows) == list(pm.reg_phase_set), name
        assert set(getattr(pm, name).rows) == scalar_keys, name


@pytest.mark.parametrize("start_tap", [0, 6])
def test_start_tap_window_binds_and_objective_matches_scalar(start_tap):
    case = case_with_start_taps(start_tap)
    free_model, free = solve_perf(case)
    # Without the window some regulator leaves [start - 1, start + 1].
    assert (np.abs(selected_taps(free_model) - start_tap) > 1).any()

    _, sres = solve_scalar(case, reg_start_tap_limit=1)
    pm, pres = solve_perf(case, reg_start_tap_limit=1)

    assert pres.objective_value == pytest.approx(
        sres.objective_value, abs=1e-4, rel=1e-4
    )
    assert pres.objective_value >= free.objective_value - 1e-6

    # Windowed taps stay inside the window and sit on its edge (binding).
    taps = selected_taps(pm)
    assert (np.abs(taps - start_tap) <= 1).all()
    assert (np.abs(taps - start_tap) == 1).any()


def test_window_applies_to_first_step_only():
    case = case_with_start_taps(0, n_steps=2)
    sm, sres = solve_scalar(case, reg_start_tap_limit=1, reg_tap_change_limit=2)
    pm, pres = solve_perf(case, reg_start_tap_limit=1, reg_tap_change_limit=2)
    assert pres.objective_value == pytest.approx(
        sres.objective_value, abs=1e-4, rel=1e-4
    )
    taps = selected_taps(pm)
    assert (np.abs(taps[:, 0]) <= 1).all()
    assert (np.abs(np.diff(taps, axis=1)) <= 2).all()


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_invalid_window_raises(bad):
    case = case_with_start_taps(0)
    with pytest.raises(
        ValueError, match="reg_start_tap_limit must be a nonnegative integer"
    ):
        perf.create_lindist_model(
            case, control_regulators=True, reg_start_tap_limit=bad
        )


def test_invalid_tap_change_limit_still_raises():
    case = case_with_start_taps(0)
    with pytest.raises(
        ValueError, match="reg_tap_change_limit must be a nonnegative integer"
    ):
        perf.create_lindist_model(
            case, control_regulators=True, reg_tap_change_limit=-1
        )


def test_wrapper_accepts_reg_start_tap_limit():
    case = case_with_start_taps(6)
    result = case.run_opf(
        objective="substation_power",
        wrapper="cvxpy",
        solver="highs",
        control_variable="",
        control_regulators=True,
        reg_start_tap_limit=1,
    )
    taps = result.reg_taps[["a", "b", "c"]].to_numpy()
    assert (np.abs(taps - 6) <= 1).all()
