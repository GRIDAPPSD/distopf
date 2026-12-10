"""Parity of gad_models with pyomo_models on bundled cases (via ``to_gad_case``).

* Fixed devices (power flow): voltages and flows match to ~1e-5. BranchFlow
  is nonconvex, so the GAD model starts at the pyomo solution (see
  ``solve_both``) and must stay there; IEEE 13 BranchFlow does not converge in either model,
  so the fixture is only built with it.
* Q control: GAD generators are ganged (one Q per device), so the GAD loss is
  at least the pyomo loss, and equal when pyomo's generators are ``balanced``.
* Switched capacitors and regulator taps: GAD devices switch all phases
  together, so the GAD objective is at least the pyomo objective.
* Batteries: both models keep SOC as a fraction of ``energy_capacity``, so
  the dispatch and SOC match.
"""

from __future__ import annotations

from math import sqrt

import pandas as pd
import pyomo.environ as pyo
import pytest
from pyomo.util.calc_var_value import calculate_variable_from_constraint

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
LOSS = {
    "lindist": gad_models.loss_objective_rule,
    "branchflow": gad_models.common.objectives.loss_objective_auto_rule,
}


# Losses are ~1e-2 pu, so ipopt stops with Q decisions ~1e-4 from the optimum;
# scaling the objective by 1e3 converges the controlled cases to ~1e-6.
def scaled(rule):
    # One-argument rule: pyomo passes an index to rules with more parameters.
    return lambda model: 1e3 * rule(model)


SCALED_LOSS = {name: scaled(rule) for name, rule in LOSS.items()}
FORMULATIONS = {
    "lindist": (pyomo_models.create_lindist_model, gad_models.create_lindist_model),
    "branchflow": (
        pyomo_models.create_nl_branchflow_model,
        gad_models.create_nl_branchflow_model,
    ),
}


def legacy_case(name: str, **kwargs) -> distopf.Case:
    """Bundled case with loose voltage limits (0.5-1.5 pu).

    ieee123_30der violates 0.95 pu without voltage control, which makes every
    model infeasible; the limits are not what these tests compare.
    """
    case = distopf.create_case(distopf.CASES_DIR / "csv" / name, **kwargs)
    case.bus_data["v_min"] = 0.5
    case.bus_data["v_max"] = 1.5
    return case


def fixed_devices(case: distopf.Case) -> distopf.Case:
    """Every generator fixed and no batteries: a power flow."""
    case.gen_data["control_variable"] = ""
    case.bat_data = case.bat_data.iloc[0:0]
    return case


NETWORK_VARIABLES = ("v2", "p_flow", "q_flow", "l_flow", "v2_reg")
BATTERY_VARIABLES = ("p_bat", "q_bat", "p_charge", "p_discharge", "soc")
# GAD device variables and the equality constraint that fixes them (same index).
DEFINED_BY = (
    ("p_gen", "gen_constant_p"),
    ("q_gen", "gen_constant_q"),
    ("p_pv", "pv_constant_p"),
    ("q_pv", "pv_constant_q"),
    ("p_load", "cvr_p_load"),
    ("q_load", "cvr_q_load"),
    ("q_cap", "capacitor_injection"),
)


def start_network(target, source, names=NETWORK_VARIABLES) -> None:
    """Start ``target``'s variables ``names`` at ``source``'s values (same indices)."""
    for name in names:
        if not (hasattr(target, name) and hasattr(source, name)):
            continue
        values = getattr(source, name)
        for index, var in getattr(target, name).items():
            if index in values:
                var.value = values[index].value


def start_batteries(gad_model, pyomo_model) -> None:
    """Start GAD battery totals at pyomo_models' values.

    Both models list the batteries in ``bat_data`` row order; pyomo's
    per-phase ``p_bat``/``q_bat`` are summed into the GAD device totals.
    """
    pairs = list(zip(gad_model.bat_set, pyomo_model.bat_set, strict=True))
    for gad_device, pyomo_device in pairs:
        phases = pyomo_model.bat_phases_by_device[pyomo_device]
        for t in gad_model.time_set:
            for name in ("p_bat", "q_bat"):
                pyomo_var = getattr(pyomo_model, name)
                total = sum(pyomo_var[pyomo_device, ph, t].value for ph in phases)
                getattr(gad_model, name)[gad_device, t].value = total
            for name in ("p_charge", "p_discharge", "soc"):
                value = getattr(pyomo_model, name)[pyomo_device, t].value
                getattr(gad_model, name)[gad_device, t].value = value


def start_currents(model) -> None:
    """Squared currents ``l_flow`` consistent with the flows and voltages."""

    def squared(fb, tb, phase, t):
        p = model.p_flow[fb, tb, phase, t].value or 0.0
        q = model.q_flow[fb, tb, phase, t].value or 0.0
        v2 = model.v2[fb, phase, t].value if (fb, phase, t) in model.v2 else 1.0
        return (p * p + q * q) / (v2 or 1.0)

    for (fb, tb, pair, t), var in model.l_flow.items():
        first, second = pair[: len(pair) // 2], pair[len(pair) // 2 :]
        var.value = sqrt(squared(fb, tb, first, t) * squared(fb, tb, second, t))


def start_fixed_devices(model) -> None:
    """Set each fixed device variable from the equality constraint that defines it."""
    for variable, constraint in DEFINED_BY:
        if not hasattr(model, constraint):
            continue
        for index, con in getattr(model, constraint).items():
            calculate_variable_from_constraint(getattr(model, variable)[index], con)


def solve_both(
    case,
    formulation,
    objective,
    solver="ipopt",
    gad_case=None,
    prepare_pyomo=None,
    **options,
):
    """(pyomo result, gad result) of the same case, formulation and objective.

    BranchFlow is nonconvex (``l_ab^2 = l_aa * l_bb`` leaves the sign of the
    off-diagonal currents free) and ipopt does not converge on ieee123_30der
    from its default start, so pyomo's BranchFlow starts at its LinDist
    solution and the GAD BranchFlow at pyomo's solution: GAD must stay there.
    The batteries start there too: from the default battery start (P = 0,
    SOC = 0.5) next to a solved network, ipopt fails on pyomo_models'
    BranchFlow ("Error in step computation").
    """
    pyomo_factory, gad_factory = FORMULATIONS[formulation]
    gad_case = to_gad_case(case) if gad_case is None else gad_case
    prepare_pyomo = prepare_pyomo or (lambda model: None)
    pyomo_model = pyomo_factory(case, **options)
    pyomo_models.set_objective(pyomo_model, objective)
    prepare_pyomo(pyomo_model)
    if formulation == "branchflow":
        lindist = pyomo_models.create_lindist_model(case, **options)
        pyomo_models.set_objective(lindist, LOSS["lindist"])
        prepare_pyomo(lindist)
        pyomo_models.solve(lindist, solver, duals=False)
        start_network(pyomo_model, lindist, NETWORK_VARIABLES + BATTERY_VARIABLES)
        start_currents(pyomo_model)
    pyomo_result = pyomo_models.solve(pyomo_model, solver, duals=False)
    gad_model = gad_factory(gad_case, **options)
    gad_models.set_objective(gad_model, objective)
    if formulation == "branchflow":
        start_network(gad_model, pyomo_model)
        start_batteries(gad_model, pyomo_model)
        start_fixed_devices(gad_model)
    return pyomo_result, gad_models.solve(gad_model, solver, duals=False)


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
    pyomo_result, gad_result = solve_both(case, formulation, LOSS[formulation])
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
def test_q_control_ganged_is_at_least_pyomo():
    """LinDist only: its loss QP is convex, so both optima are global. (The
    nonconvex BranchFlow can reach different local optima.)"""
    pyomo_result, gad_result = solve_both(q_control_case(), "lindist", LOSS["lindist"])
    assert gad_result.objective_value >= pyomo_result.objective_value - TOL


@needs_ipopt
@pytest.mark.parametrize("formulation", ["lindist", "branchflow"])
def test_q_control_matches_pyomo_balanced_generators(formulation):
    case = q_control_case()
    gad_case = to_gad_case(case)  # every generator is equal per phase -> ganged
    assert (gad_case.gen_data.phases == "abc").all()
    case.gen_data["balanced"] = True

    def drop_redundant_p_limits(model):
        # P is fixed at p_available in Q control and p_available < s_max, so
        # pyomo's upper P limit is active at the same value as gen_constant_p.
        # With that duplicate active constraint ipopt stops (termination "other").
        model.gen_p_limits.deactivate()

    pyomo_result, gad_result = solve_both(
        case,
        formulation,
        SCALED_LOSS[formulation],
        gad_case=gad_case,
        prepare_pyomo=drop_redundant_p_limits,
    )
    assert gad_result.objective_value == pytest.approx(
        pyomo_result.objective_value, rel=1e-6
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
    """With the case's own 0.95-1.05 pu limits. With the loose limits of
    ``legacy_case`` the objective pulls the voltages far down, the big-M tap
    relaxation is weak and HiGHS does not finish the tap MILPs in minutes
    (pyomo_models and gad_models alike)."""
    case = fixed_devices(distopf.create_case(distopf.CASES_DIR / "csv" / "ieee123_30der"))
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
def test_batteries_match_pyomo(formulation):
    case = legacy_case("ieee123_30der", n_steps=4)
    case.gen_data["control_variable"] = ""
    # Losses are strictly convex in the flows, so the battery dispatch is unique.
    pyomo_result, gad_result = solve_both(case, formulation, SCALED_LOSS[formulation])
    assert gad_result.objective_value == pytest.approx(
        pyomo_result.objective_value, rel=1e-5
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
@pytest.mark.parametrize(
    "source, formulation",
    [
        ("fixture", "lindist"),
        ("ieee123_30der", "lindist"),
        ("ieee123_30der", "branchflow"),
    ],
)
def test_end_to_end(request, source, formulation):
    gad_case = (
        request.getfixturevalue("gad_case") if source == "fixture" else migrated_ieee123()
    )
    model = FORMULATIONS[formulation][1](gad_case)
    gad_models.set_objective(model, gad_models.common.objectives.loss_objective_auto_rule)
    if formulation == "branchflow":  # same start as solve_both (see there)
        lindist = gad_models.create_lindist_model(gad_case)
        gad_models.set_objective(lindist, LOSS["lindist"])
        gad_models.solve(lindist, "ipopt", duals=False)
        start_network(model, lindist, NETWORK_VARIABLES + BATTERY_VARIABLES)
        start_currents(model)
    result = gad_models.solve(model, "ipopt", duals=True)
    pfr = gad_models.to_power_flow_result(result, gad_case, solver="ipopt")
    assert pfr.voltages is not None
    assert pfr.active_power_generation is not None
    setpoints = gad_models.result_setpoints(result, t=gad_case.start_step)
    assert set(setpoints) <= {"gen_data", "pv_data", "bat_data", "cap_data", "reg_data"}
    for table, frame in setpoints.items():
        assert set(frame.index) == set(getattr(gad_case, table).device_name)


def test_fixture_branchflow_builds_with_every_provider(gad_case):
    """Built only: BranchFlow on the IEEE 13 network does not converge in
    pyomo_models either (ipopt reaches its iteration limit), so the fixture is
    not solved with it."""
    model = gad_models.create_nl_branchflow_model(gad_case)
    gad_models.set_objective(model, gad_models.common.objectives.loss_objective_i2r_rule)
    for component in ("p_gen", "p_pv", "p_bat", "q_cap", "v2_reg", "p_load", "l_flow"):
        assert len(getattr(model, component)) > 0
