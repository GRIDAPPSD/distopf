"""Regulators with different num_taps tap-controlled together (vectorized vs scalar)."""

from __future__ import annotations

import numpy as np

import distopf as opf
from distopf import cvxpy_models as scalar
from distopf import cvxpy_models_performance as perf
from distopf.cvxpy_models.common import objectives as sobj
from distopf.cvxpy_models_performance.common import objectives as pobj

from .test_core_network_parity import assert_frames_close


def mixed_tap_case():
    """ieee13 with the two outer regulators on 16 taps and the middle one on 32."""
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    case.bus_data["v_min"], case.bus_data["v_max"] = 0.8, 1.2
    case.reg_data["num_taps"] = [16, 32, 16]
    return case


def test_structure_matches_scalar_for_mixed_taps():
    case = mixed_tap_case()
    sm = scalar.create_lindist_model(case, control_regulators=True)
    pm = perf.create_lindist_model(case, control_regulators=True)
    assert set(sm.constraint_names) == set(pm.constraint_names)
    assert set(sm.var_names) == set(pm.var_names)
    for name in sm.var_names:
        assert getattr(pm, name).size == len(getattr(sm, name)), name


def test_positions_a_regulator_does_not_have_are_fixed_to_zero():
    pm = perf.create_lindist_model(mixed_tap_case(), control_regulators=True)
    lower, upper = pm.u_reg.attributes["bounds"]
    # 16-tap regulator (branch 1->2): positions 8..24 exist (neutral 16)
    row = pm.reg_phase_set.pos[(1, 2, "a")]
    for k in range(33):
        assert (upper[row, k, 0] == 1.0) == (8 <= k <= 24)
    # 32-tap regulator (branch 2->3): every position exists
    assert (upper[pm.reg_phase_set.pos[(2, 3, "a")], :, 0] == 1.0).all()
    assert (lower == 0.0).all()


def test_uniform_taps_have_no_bounded_variable():
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    pm = perf.create_lindist_model(case, control_regulators=True)
    assert pm.u_reg.attributes["bounds"] is None


def test_mixed_taps_numeric_parity_with_scalar():
    case = mixed_tap_case()
    sm = scalar.create_lindist_model(case, control_regulators=True)
    pm = perf.create_lindist_model(case, control_regulators=True)
    scalar.set_objective(sm, sobj.voltage_min_objective_rule)
    perf.set_objective(pm, pobj.voltage_min_objective_rule)
    rs = scalar.solve(sm, solver="HIGHS")
    rp = perf.solve(pm, solver="HIGHS")

    np.testing.assert_allclose(
        rs.objective_value, rp.objective_value, rtol=1e-4, atol=1e-5
    )
    assert_frames_close(rs.reg_taps, rp.reg_taps)

    # Positions that do not exist for the 16-tap regulator stay at zero, and the
    # chosen position stays inside its own range (neutral 16, half 8).
    u = rp.u_reg
    head = u[(u["fb"] == 1) & (u["tb"] == 2)]
    assert (head.loc[(head["tap"] < 8) | (head["tap"] > 24), "value"] == 0.0).all()
    selected = head[head["value"] > 0.5]
    assert ((selected["tap"] - 16).abs() <= 8).all()
