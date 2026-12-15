"""The disaggregated ("mccormick") regulator formulation matches the big-M one.

Selected with ``reg_formulation="mccormick"`` in ``create_lindist_model`` / ``run_opf``.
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


def create_mccormick_model(case, **options):
    """LinDist model with the McCormick regulator formulation."""
    return pyomo_models.create_lindist_model(
        case, reg_formulation="mccormick", **options
    )


def solve_lp(model) -> float:
    pyomo_models.set_objective(model, substation_power_objective_rule)
    result = pyo.SolverFactory("appsi_highs").solve(model)
    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    return pyo.value(model.objective)


def ieee13_case(v_min=0.8, v_max=1.2, shift=0):
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    case.bus_data["v_min"], case.bus_data["v_max"] = v_min, v_max
    for ph in "abc":
        case.reg_data[f"tap_{ph}"] = case.reg_data[f"tap_{ph}"] + shift
    return case


def mixed_tap_case(head_tap: int):
    """ieee13 with the two outer regulators on 16 taps and the middle one on 32."""
    case = ieee13_case()
    case.reg_data["num_taps"] = [16, 32, 16]
    outer = case.reg_data.index[[0, 2]]
    for ph in "abc":
        case.reg_data.loc[outer, f"tap_{ph}"] = head_tap
    return case


def selected_taps(model) -> dict:
    return {
        (fb, tb, ph, t): k
        for (fb, tb, ph, k, t), u in model.u_reg.items()
        if pyo.value(u) > 0.5
    }


@pytest.mark.parametrize("shift", [0, 3, -4])
def test_mccormick_keeps_every_fixed_tap_solution(shift):
    """Forcing the tap setting gives the same answer as the fixed-tap LP."""
    case = ieee13_case(shift=shift)
    fixed = pyomo_models.create_lindist_model(case)
    expected = solve_lp(fixed)

    model = create_mccormick_model(case, control_regulators=True)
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
    # w = u * v2
    for (fb, tb, ph, k, t), w in model.w_reg.items():
        expected_w = pyo.value(model.u_reg[fb, tb, ph, k, t]) * pyo.value(
            model.v2[fb, ph, t]
        )
        assert pyo.value(w) == pytest.approx(expected_w, abs=1e-9)


@pytest.mark.parametrize(
    "limits",
    [(0.8, 1.2), (0.95, 1.05)],
    ids=["generous_limits", "default_limits"],
)
def test_free_taps_match_big_m_objective(limits):
    case = ieee13_case(*limits)
    big_m = pyomo_models.create_lindist_model(case, control_regulators=True)
    mccormick = create_mccormick_model(case, control_regulators=True)
    assert solve_lp(mccormick) == pytest.approx(solve_lp(big_m), abs=1e-6)


def test_voltage_slacks_use_the_unlimited_bounds():
    """Without hard limits the model still builds, solves and matches big-M."""
    case = ieee13_case(0.95, 1.05)
    big_m = pyomo_models.create_lindist_model(
        case, control_regulators=True, voltage_slacks=True
    )
    mccormick = create_mccormick_model(
        case, control_regulators=True, voltage_slacks=True
    )
    assert solve_lp(mccormick) == pytest.approx(solve_lp(big_m), abs=1e-6)


def test_mccormick_replaces_the_big_m_constraints():
    case = ieee13_case()
    big_m = pyomo_models.create_lindist_model(case, control_regulators=True)
    mccormick = create_mccormick_model(case, control_regulators=True)
    assert hasattr(big_m, "reg_tap_upper") and not hasattr(big_m, "w_reg")
    assert hasattr(mccormick, "reg_w_upper") and hasattr(mccormick, "w_reg")
    assert not hasattr(mccormick, "reg_tap_upper")
    assert not hasattr(mccormick, "reg_tap_lower")
    # same binaries
    assert set(mccormick.u_reg.keys()) == set(big_m.u_reg.keys())
    assert set(mccormick.w_reg.keys()) == set(mccormick.u_reg.keys())


def test_tap_change_limit_still_applies():
    case = ieee13_case()
    model = create_mccormick_model(
        case, control_regulators=True, reg_tap_change_limit=1
    )
    assert hasattr(model, "reg_tap_change_upper")


def test_mixed_tap_counts_keep_unavailable_positions_at_zero():
    case = mixed_tap_case(head_tap=0)
    big_m = pyomo_models.create_lindist_model(case, control_regulators=True)
    model = create_mccormick_model(case, control_regulators=True)
    assert max(model.tap_set) == 32
    assert solve_lp(model) == pytest.approx(solve_lp(big_m), abs=1e-6)
    for (fb, tb, ph, k, t), w in model.w_reg.items():
        half = 8 if (fb, tb) in {(1, 2), (4, 5)} else 16
        if abs(k - 16) > half:
            assert w.fixed and pyo.value(w) == 0
            assert pyo.value(model.u_reg[fb, tb, ph, k, t]) == 0
    for (fb, tb, ph, t), k in selected_taps(model).items():
        half = 8 if (fb, tb) in {(1, 2), (4, 5)} else 16
        assert abs(k - 16) <= half


@pytest.mark.parametrize("head_tap", [0, 5, -6])
def test_mixed_tap_counts_forced_taps_match_fixed_tap_solution(head_tap):
    case = mixed_tap_case(head_tap)
    expected = solve_lp(pyomo_models.create_lindist_model(case))
    model = create_mccormick_model(case, control_regulators=True)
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


def test_unknown_reg_formulation_is_rejected():
    with pytest.raises(ValueError, match="reg_formulation"):
        pyomo_models.create_lindist_model(
            ieee13_case(), control_regulators=True, reg_formulation="nope"
        )


def test_run_opf_result_taps_reproduce_the_voltages():
    """run_opf builds its result tables, and the reported taps give its voltages.

    Many tap sets tie in objective, so the taps are compared through a fixed-tap
    rerun rather than against the big-M taps.
    """
    options = dict(backend="pyomo", solver="appsi_highs")
    case = ieee13_case()
    result = case.run_opf(
        substation_power_objective_rule,
        control_regulators=True,
        reg_formulation="mccormick",
        **options,
    )
    assert result.reg_taps is not None
    fixed = ieee13_case()
    for row in result.reg_taps.itertuples(index=False):
        rows = (fixed.reg_data.fb == row.fb) & (fixed.reg_data.tb == row.tb)
        for ph in "abc":
            fixed.reg_data.loc[rows, f"tap_{ph}"] = getattr(row, ph)
    rerun = fixed.run_opf(substation_power_objective_rule, **options)
    difference = (
        result.voltages.select_dtypes("number") - rerun.voltages.select_dtypes("number")
    ).abs()
    assert difference.max().max() == pytest.approx(0, abs=1e-8)


def test_raw_result_has_w_reg_in_tidy_form():
    case = ieee13_case()
    raw = case.run_opf(
        substation_power_objective_rule,
        control_regulators=True,
        reg_formulation="mccormick",
        raw_result=True,
        backend="pyomo",
        solver="appsi_highs",
    )
    assert {"tap", "value"} <= set(raw.w_reg.columns)
    assert len(raw.w_reg) == len(raw.u_reg)
