"""Parity of gad_models with pyomo_models on bundled cases (via ``to_gad_case``).

* Fixed devices (power flow): voltages and flows match to ~1e-5.
* Q control: GAD generators are ganged (one Q per device), so the GAD loss is
  at least the pyomo loss, and equal when pyomo's generators are ``balanced``.
* Switched capacitors and regulator taps: GAD devices switch all phases
  together, so the GAD objective is at least the pyomo objective.
* Batteries: GAD's SOC equation divides the energy by ``energy_capacity`` and
  pyomo_models' does not, so the batteries are compared with
  ``energy_capacity = 1``, where the two agree.
"""

from __future__ import annotations

import pandas as pd
import pyomo.environ as pyo
import pytest

import distopf
from distopf import pyomo_models
from distopf import gad_models
from distopf.gad_models.common.migrate import to_gad_case

HAS_IPOPT = pyo.SolverFactory("ipopt").available(exception_flag=False)
HAS_HIGHS = pyo.SolverFactory("appsi_highs").available(exception_flag=False)
needs_ipopt = pytest.mark.skipif(not HAS_IPOPT, reason="ipopt not available")
needs_highs = pytest.mark.skipif(not HAS_HIGHS, reason="appsi_highs not available")

TOL = 1e-5
PHASES = ["a", "b", "c", "s1", "s2"]
FORMULATIONS = {
    "lindist": (pyomo_models.create_lindist_model, gad_models.create_lindist_model),
    "branchflow": (
        pyomo_models.create_nl_branchflow_model,
        gad_models.create_nl_branchflow_model,
    ),
}


def legacy_case(name: str, **kwargs) -> distopf.Case:
    return distopf.create_case(distopf.CASES_DIR / "csv" / name, **kwargs)


def fixed_devices(case: distopf.Case) -> distopf.Case:
    """Every generator fixed, no batteries and loose voltage limits: a power flow."""
    case.gen_data["control_variable"] = ""
    case.bat_data = case.bat_data.iloc[0:0]
    case.bus_data["v_min"] = 0.5
    case.bus_data["v_max"] = 1.5
    return case


def solve_both(case, formulation, objective, solver="ipopt", **options):
    """(pyomo result, gad result) of the same case, formulation and objective."""
    pyomo_factory, gad_factory = FORMULATIONS[formulation]
    gad_case = to_gad_case(case)
    pyomo_model = pyomo_factory(case, **options)
    pyomo_models.set_objective(pyomo_model, objective)
    gad_model = gad_factory(gad_case, **options)
    gad_models.set_objective(gad_model, objective)
    return (
        pyomo_models.solve(pyomo_model, solver, duals=False),
        gad_models.solve(gad_model, solver, duals=False),
    )


def max_difference(left: pd.DataFrame, right: pd.DataFrame, keys: list[str]) -> float:
    """Largest |left - right| over the phase columns, rows matched on ``keys``."""
    phases = [ph for ph in PHASES if ph in left.columns and ph in right.columns]
    merged = left[keys + phases].merge(
        right[keys + phases], on=keys, suffixes=("_l", "_r"), validate="1:1"
    )
    assert len(merged) == len(left) == len(right)
    diffs = [
        (merged[f"{ph}_l"] - merged[f"{ph}_r"]).abs().max(skipna=True) for ph in phases
    ]
    return float(pd.Series(diffs).fillna(0.0).max())


def assert_same_power_flow(pyomo_result, gad_result) -> None:
    assert max_difference(pyomo_result.voltages, gad_result.voltages, ["name", "t"]) < TOL
    flow_keys = ["from_name", "to_name", "t"]
    assert max_difference(pyomo_result.p_flow, gad_result.p_flow, flow_keys) < TOL
    assert max_difference(pyomo_result.q_flow, gad_result.q_flow, flow_keys) < TOL


# --------------------------------------------------------------------------- #
# Power flow (no controls)
# --------------------------------------------------------------------------- #


@needs_ipopt
@pytest.mark.parametrize("formulation", ["lindist", "branchflow"])
@pytest.mark.parametrize("name", ["ieee123_30der", "triplex_pv"])
def test_power_flow_matches_pyomo(name, formulation):
    case = fixed_devices(legacy_case(name))
    pyomo_result, gad_result = solve_both(
        case, formulation, gad_models.none_rule
    )
    assert_same_power_flow(pyomo_result, gad_result)


# --------------------------------------------------------------------------- #
# Q control
# --------------------------------------------------------------------------- #


def q_control_case() -> distopf.Case:
    case = legacy_case("ieee123_30der")
    case.bat_data = case.bat_data.iloc[0:0]
    assert set(case.gen_data.control_variable) == {"Q"}
    return case


@needs_ipopt
@pytest.mark.parametrize(
    "formulation, objective",
    [
        ("lindist", gad_models.loss_objective_rule),
        ("branchflow", gad_models.common.objectives.loss_objective_auto_rule),
    ],
)
def test_q_control_ganged_is_at_least_pyomo(formulation, objective):
    pyomo_result, gad_result = solve_both(q_control_case(), formulation, objective)
    assert gad_result.objective_value >= pyomo_result.objective_value - TOL


@needs_ipopt
@pytest.mark.parametrize(
    "formulation, objective",
    [
        ("lindist", gad_models.loss_objective_rule),
        ("branchflow", gad_models.common.objectives.loss_objective_auto_rule),
    ],
)
def test_q_control_matches_pyomo_balanced_generators(formulation, objective):
    case = q_control_case()
    pyomo_factory, gad_factory = FORMULATIONS[formulation]
    gad_case = to_gad_case(case)  # every generator is equal per phase -> ganged
    assert (gad_case.gen_data.phases == "abc").all()
    case.gen_data["balanced"] = True
    pyomo_model = pyomo_factory(case)
    pyomo_models.set_objective(pyomo_model, objective)
    gad_model = gad_factory(gad_case)
    gad_models.set_objective(gad_model, objective)
    pyomo_result = pyomo_models.solve(pyomo_model, "ipopt", duals=False)
    gad_result = gad_models.solve(gad_model, "ipopt", duals=False)
    assert gad_result.objective_value == pytest.approx(
        pyomo_result.objective_value, abs=TOL
    )
    assert_same_power_flow(pyomo_result, gad_result)


# --------------------------------------------------------------------------- #
# Switched capacitors and regulator taps (MILP)
# --------------------------------------------------------------------------- #


@needs_highs
@pytest.mark.parametrize(
    "options",
    [
        dict(control_capacitors=True),
        dict(control_regulators=True),
        dict(control_capacitors=True, control_regulators=True),
    ],
    ids=["caps", "regs", "caps+regs"],
)
def test_mixed_integer_ganged_is_at_least_pyomo(options):
    case = fixed_devices(legacy_case("ieee123_30der"))
    pyomo_result, gad_result = solve_both(
        case,
        "lindist",
        gad_models.voltage_min_objective_rule,
        solver="appsi_highs",
        **options,
    )
    gap = gad_result.objective_value - pyomo_result.objective_value
    assert gap >= -1e-6


# --------------------------------------------------------------------------- #
# Batteries
# --------------------------------------------------------------------------- #


@needs_ipopt
@pytest.mark.parametrize("formulation", ["lindist", "branchflow"])
def test_batteries_match_pyomo_with_unit_energy_capacity(formulation):
    case = legacy_case("ieee123_30der", n_steps=4)
    case.gen_data["control_variable"] = ""
    case.bat_data["energy_capacity"] = 1.0
    pyomo_result, gad_result = solve_both(
        case, formulation, gad_models.substation_cost_objective_rule
    )
    assert gad_result.objective_value == pytest.approx(
        pyomo_result.objective_value, rel=1e-6, abs=TOL
    )
    assert_same_power_flow(pyomo_result, gad_result)
    soc = gad_result.soc.merge(
        pyomo_result.soc, on=["name", "t"], suffixes=("_gad", "_pyomo")
    )
    assert (soc.value_gad - soc.value_pyomo).abs().max() < TOL


# --------------------------------------------------------------------------- #
# End to end: every provider, results, PowerFlowResult and setpoints
# --------------------------------------------------------------------------- #


def migrated_ieee123() -> gad_models.common.case.GadCase:
    return to_gad_case(legacy_case("ieee123_30der", n_steps=2))


@needs_ipopt
@pytest.mark.parametrize("formulation", ["lindist", "branchflow"])
@pytest.mark.parametrize("source", ["fixture", "ieee123_30der"])
def test_end_to_end(request, source, formulation):
    gad_case = (
        request.getfixturevalue("gad_case") if source == "fixture" else migrated_ieee123()
    )
    model = FORMULATIONS[formulation][1](gad_case)
    gad_models.set_objective(model, gad_models.common.objectives.loss_objective_auto_rule)
    result = gad_models.solve(model, "ipopt", duals=True)
    pfr = gad_models.to_power_flow_result(result, gad_case, solver="ipopt")
    assert pfr.voltages is not None
    assert pfr.active_power_generation is not None
    setpoints = gad_models.result_setpoints(result, t=gad_case.start_step)
    assert set(setpoints) <= {"gen_data", "pv_data", "bat_data", "cap_data", "reg_data"}
    for table, frame in setpoints.items():
        assert set(frame.index) == set(getattr(gad_case, table).device_name)
