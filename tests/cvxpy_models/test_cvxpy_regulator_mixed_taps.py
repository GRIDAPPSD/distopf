"""Regulators with different num_taps tap-controlled together (cvxpy_models vs pyomo_models).

Mirror of ``tests/pyomo_models/test_regulator_mixed_taps.py``.
"""

import numpy as np
import pyomo.environ as pyo
import pytest

import distopf as opf
from distopf import cvxpy_models as cvx
from distopf import pyomo_models
from distopf.cvxpy_models.common import objectives as cvx_obj
from distopf.pyomo_models.common.objectives import substation_power_objective_rule

def _mip_solver_available() -> bool:
    return pyo.SolverFactory("appsi_highs").available(exception_flag=False)


def mixed_tap_case(head_tap: int):
    """ieee13 with the two outer regulators on 16 taps and the middle one on 32."""
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    case.bus_data["v_min"], case.bus_data["v_max"] = 0.8, 1.2
    case.reg_data["num_taps"] = [16, 32, 16]
    outer = case.reg_data.index[[0, 2]]
    for ph in "abc":
        case.reg_data.loc[outer, f"tap_{ph}"] = head_tap
    return case


def test_structure_matches_pyomo_for_mixed_taps():
    case = mixed_tap_case(head_tap=0)
    pm = pyomo_models.create_lindist_model(case, control_regulators=True)
    cm = cvx.create_lindist_model(case, control_regulators=True)
    pyo_names = {c.local_name for c in pm.component_objects(pyo.Constraint, active=True)}
    assert set(cm.constraint_names) == pyo_names
    assert set(cm.u_reg.keys()) == set(pm.u_reg.keys())


def test_positions_a_regulator_does_not_have_are_fixed_to_zero():
    cm = cvx.create_lindist_model(mixed_tap_case(head_tap=0), control_regulators=True)
    # 16-tap regulator (branch 1->2): positions 8..24 exist (neutral 16), rest fixed
    # Unavailable positions carry bounds=[0, 0]; available ones are unbounded.
    for k in range(33):
        is_fixed = cm.u_reg[1, 2, "a", k, 0].bounds is not None
        assert is_fixed != (8 <= k <= 24)
    # 32-tap regulator (branch 2->3): every position exists
    assert all(cm.u_reg[2, 3, "a", k, 0].bounds is None for k in range(33))


@pytest.mark.skipif(not _mip_solver_available(), reason="HiGHS (appsi) not available")
def test_mixed_taps_numeric_parity_with_pyomo():
    case = mixed_tap_case(head_tap=0)
    pm = pyomo_models.create_lindist_model(case, control_regulators=True)
    cm = cvx.create_lindist_model(case, control_regulators=True)

    pyomo_models.set_objective(pm, substation_power_objective_rule)
    cvx.set_objective(cm, cvx_obj.substation_power_objective_rule)
    pres = pyomo_models.solve(pm, solver="appsi_highs", duals=False)
    cres = cvx.solve(cm, solver="HIGHS")

    assert cres.objective_value == pytest.approx(pres.objective_value, abs=1e-4, rel=1e-4)

    # Positions that do not exist for a regulator must stay at zero.
    u = cres.u_reg
    unavailable = u[(u["fb"] == 1) & (u["tb"] == 2) & ((u["tap"] < 8) | (u["tap"] > 24))]
    assert np.allclose(unavailable["value"].to_numpy(float), 0.0)
    # The 16-tap regulator stays inside its own range (neutral 16, half 8).
    selected = u[(u["value"] > 0.5) & (u["fb"] == 1) & (u["tb"] == 2)]
    assert ((selected["tap"] - 16).abs() <= 8).all()
