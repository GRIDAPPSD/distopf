"""Every gad_models objective builds and solves on the device-level fixture."""

import pyomo.environ as pyo
import pytest
from pyomo.core.expr.visitor import identify_variables

import distopf
from distopf.gad_models import create_lindist_model, create_nl_branchflow_model, solve
from distopf.gad_models.common import objectives as obj
from distopf.gad_models.common.migrate import to_gad_case

from .test_parity_pyomo import start_currents, start_network

HAS_IPOPT = pyo.SolverFactory("ipopt").available(exception_flag=False)
pytestmark = pytest.mark.skipif(not HAS_IPOPT, reason="ipopt not available")

RULES = [
    obj.none_rule,
    obj.loss_objective_rule,
    obj.loss_objective_auto_rule,
    obj.substation_power_objective_rule,
    obj.voltage_deviation_objective_rule,
    obj.voltage_min_objective_rule,
    obj.generation_curtailment_objective_rule,
    obj.cost_minimization_rule,
    obj.substation_cost_objective_rule,
    obj.gen_cost_rule,
    obj.total_cost_rule,
    obj.generation_cost_with_substation_quadratic_penalty_objective_rule,
    obj.demand_charge_objective_rule,
    obj.combined_energy_and_demand_charge_objective_rule,
    obj.voltage_violation_penalty,
    obj.voltage_violation_penalty_quadratic,
    obj.thermal_violation_penalty,
    obj.generator_violation_penalty,
    obj.battery_violation_penalty,
    obj.soc_violation_penalty,
    obj.admm_v_up_penalty,
    obj.admm_s_up_penalty,
    obj.admm_v_down_penalty,
    obj.admm_s_down_penalty,
    obj.voltage_slack_penalty,
    obj.thermal_slack_penalty,
    obj.swing_voltage_slack_penalty,
]

ADDERS = [
    obj.add_loss_objective,
    obj.add_substation_power_objective,
    obj.add_voltage_deviation_objective,
    obj.add_generation_cost_with_substation_quadratic_penalty_objective,
    obj.add_penalized_loss_objective,
    obj.add_penalized_substation_power_objective,
]


@pytest.fixture
def case(gad_case):
    """Fixture with prices, device costs and an ADMM boundary target at bus 671."""
    gad_case.schedules["price"] = [50.0, 60.0, 70.0, 60.0]
    gad_case.schedules["671.a.p"] = [0.1] * 4
    gad_case.schedules["671.a.q"] = [0.05] * 4
    gad_case.pv_data["cost"] = 0.1
    gad_case.gen_data["cost"] = 0.2
    return gad_case


def build(case, **kwargs):
    model = create_lindist_model(case, **kwargs)
    model.demand_charge = 5.0
    return model


def variable_names(expression) -> set[str]:
    return {v.parent_component().local_name for v in identify_variables(expression)}


@pytest.mark.parametrize("rule", RULES, ids=lambda rule: rule.__name__)
def test_objective_solves(case, rule):
    model = build(case)
    # Pyomo passes an index argument (None) to rules with extra parameters, so
    # call the penalties (weight, rho, ...) with their defaults.
    obj.set_objective(model, lambda m: rule(m))
    result = solve(model, "ipopt", duals=False)
    assert result.objective_value is not None


@pytest.mark.parametrize("add", ADDERS, ids=lambda add: add.__name__)
def test_objective_adder_solves(case, add):
    model = build(case)
    add(model)
    solve(model, "ipopt", duals=False)


def test_penalized_objective_with_every_penalty_solves(case):
    model = build(case)
    obj.set_objective(
        model,
        obj.create_penalized_objective(
            obj.loss_objective_rule,
            voltage_weight=1.0,
            thermal_weight=1.0,
            generator_weight=1.0,
            battery_weight=1.0,
            soc_weight=1.0,
        ),
    )
    solve(model, "ipopt", duals=False)


def test_i2r_loss_solves_on_branchflow():
    """On migrated ieee123_30der, started at its LinDist solution: from the
    default start ipopt does not converge on this case (in pyomo_models
    either), nor on the IEEE 13 fixture network."""
    legacy = distopf.create_case(distopf.CASES_DIR / "csv" / "ieee123_30der")
    gad_case = to_gad_case(legacy)
    lindist = create_lindist_model(gad_case)
    obj.set_objective(lindist, obj.loss_objective_rule)
    solve(lindist, "ipopt", duals=False)
    model = create_nl_branchflow_model(gad_case)
    start_network(model, lindist)
    start_currents(model)
    obj.set_objective(model, obj.loss_objective_i2r_rule)
    solve(model, "ipopt", duals=False)


@pytest.mark.parametrize(
    "rule, expected",
    [
        (obj.generation_curtailment_objective_rule, {"p_gen", "p_pv"}),
        (obj.gen_cost_rule, {"p_gen", "p_pv"}),
        (obj.cost_minimization_rule, {"p_flow", "p_gen", "p_pv"}),
        (obj.generator_violation_penalty, {"p_gen", "q_gen", "p_pv", "q_pv"}),
        (obj.battery_violation_penalty, {"p_bat", "q_bat"}),
        (obj.admm_s_down_penalty, {"p_load", "q_load"}),
    ],
    ids=lambda value: getattr(value, "__name__", ""),
)
def test_device_objectives_use_device_variables(case, rule, expected):
    model = build(case)
    assert expected <= variable_names(rule(model))


def test_curtailment_is_available_minus_dispatched_pv(case):
    """Only the PV is P-controlled, so the curtailment is the PV's."""
    model = build(case)
    obj.set_objective(model, obj.generation_curtailment_objective_rule)
    solve(model, "ipopt", duals=False)
    available = sum(
        pyo.value(model.pv_p_available["pvsystem.pv1", t])
        + pyo.value(model.gen_p_available["generator.g1", t])
        for t in model.time_set
    )
    curtailed = sum(
        pyo.value(model.pv_p_available["pvsystem.pv1", t] - model.p_pv["pvsystem.pv1", t])
        for t in model.time_set
    )
    assert pyo.value(model.objective) == pytest.approx(curtailed / available, abs=1e-6)


def test_gen_cost_weights_each_device(case):
    model = build(case)
    obj.set_objective(model, obj.gen_cost_rule)
    solve(model, "ipopt", duals=False)
    expected = sum(
        0.1 * pyo.value(model.p_pv["pvsystem.pv1", t])
        + 0.2 * pyo.value(model.p_gen["generator.g1", t])
        for t in model.time_set
    )
    assert pyo.value(model.objective) == pytest.approx(expected, abs=1e-6)
