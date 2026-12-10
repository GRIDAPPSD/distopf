"""GAD results: device-level frames, bus-phase PowerFlowResult and setpoints."""

import pandas as pd
import pyomo.environ as pyo
import pytest

from distopf.gad_models import (
    create_lindist_model,
    result_setpoints,
    solve,
    to_power_flow_result,
)
from distopf.gad_models.common.fbs_case import to_fbs_case
from distopf.gad_models.common.objectives import (
    loss_objective_rule,
    set_objective,
    substation_power_objective_rule,
)

HAS_IPOPT = pyo.SolverFactory("ipopt").available(exception_flag=False)
HAS_HIGHS = pyo.SolverFactory("appsi_highs").available(exception_flag=False)
needs_ipopt = pytest.mark.skipif(not HAS_IPOPT, reason="ipopt not available")
needs_highs = pytest.mark.skipif(not HAS_HIGHS, reason="appsi_highs not available")

STEP = 0.2 / 32
DEVICE_KEYS = ["device_name", "id", "name", "t"]


@pytest.fixture
def continuous(gad_case):
    """Solved LinDist model of the fixture (no integer controls)."""
    model = create_lindist_model(gad_case)
    set_objective(model, loss_objective_rule)
    return solve(model, "ipopt", duals=True)


@pytest.fixture
def mixed_integer(gad_case):
    """Solved MILP with switched capacitors and regulator taps."""
    model = create_lindist_model(
        gad_case, control_capacitors=True, control_regulators=True
    )
    set_objective(model, substation_power_objective_rule)
    return solve(model, "appsi_highs", duals=False)


def at(frame: pd.DataFrame, device: str, t: int, column: str = "value") -> float:
    row = frame.loc[(frame.device_name == device) & (frame.t == t)]
    assert len(row) == 1
    return float(row[column].iloc[0])


def bus_value(frame: pd.DataFrame, bus: str, t: int, phase: str) -> float:
    row = frame.loc[(frame.name == bus) & (frame.t == t)]
    assert len(row) == 1
    return float(row[phase].iloc[0])


# --------------------------------------------------------------------------- #
# PyoResult: one frame per variable, keyed by device_name
# --------------------------------------------------------------------------- #


@needs_ipopt
@pytest.mark.parametrize(
    "variable, device, bus",
    [
        ("p_gen", "generator.g1", "611"),
        ("q_gen", "generator.g1", "611"),
        ("p_pv", "pvsystem.pv1", "675"),
        ("q_pv", "pvsystem.pv1", "675"),
        ("p_bat", "storage.b1", "671"),
        ("q_bat", "storage.b1", "671"),
        ("p_charge", "storage.b1", "671"),
        ("soc", "storage.b1", "671"),
    ],
)
def test_device_totals_are_one_value_per_device_and_time(
    continuous, variable, device, bus
):
    frame = getattr(continuous, variable)
    assert list(frame.columns) == [*DEVICE_KEYS, "value"]
    rows = frame.loc[frame.device_name == device]
    assert list(rows.t) == [0, 1, 2, 3]
    assert set(rows.name) == {bus}
    model = continuous.model
    expected = getattr(model, variable)[device, 2].value
    assert at(frame, device, 2) == pytest.approx(expected)


@needs_ipopt
def test_loads_are_per_device_and_phase(continuous):
    p_load = continuous.p_load
    assert DEVICE_KEYS == list(p_load.columns[:4])
    l1 = p_load.loc[(p_load.device_name == "load.l1") & (p_load.t == 0)]
    assert l1[["a", "b", "c"]].iloc[0].tolist() == pytest.approx(
        [pyo.value(continuous.model.p_load["load.l1", ph, 0]) for ph in "abc"]
    )
    l3 = p_load.loc[(p_load.device_name == "load.l3") & (p_load.t == 0)]
    assert l3.a.isna().all()
    assert l3.name.tolist() == ["645"]


@needs_ipopt
def test_capacitor_q_is_per_device_and_phase(continuous):
    q_cap = continuous.q_cap
    c1 = q_cap.loc[(q_cap.device_name == "capacitor.c1") & (q_cap.t == 0)]
    assert c1.b.isna().all()
    c3 = q_cap.loc[(q_cap.device_name == "capacitor.c3") & (q_cap.t == 0)]
    assert c3.b.iloc[0] == pytest.approx(
        pyo.value(continuous.model.q_cap["capacitor.c3", "b", 0])
    )


@needs_ipopt
def test_device_frames_one_per_table(continuous):
    devices = continuous.devices
    assert set(devices) == {
        "gen_data",
        "pv_data",
        "bat_data",
        "cap_data",
        "load_data",
    }  # no reg_data: taps are fixed without control_regulators
    gen = devices["gen_data"]
    assert list(gen.columns) == ["device_name", "type", "id", "name", "t", "p", "q"]
    assert set(gen.type) == {"generator"}
    assert at(gen, "generator.g1", 1, "p") == pytest.approx(
        at(continuous.p_gen, "generator.g1", 1)
    )
    assert set(devices["pv_data"].type) == {"pv"}
    bat = devices["bat_data"]
    assert {"p", "q", "p_charge", "p_discharge", "soc"} <= set(bat.columns)
    assert at(bat, "storage.b1", 3, "soc") == pytest.approx(
        at(continuous.soc, "storage.b1", 3)
    )
    cap = devices["cap_data"]
    # Without control_capacitors the switch states are the fixed case status.
    assert at(cap, "capacitor.c3", 0, "u") == 1
    assert at(cap, "capacitor.c1", 0, "u") == 0
    model = continuous.model
    assert at(cap, "capacitor.c3", 0, "q") == pytest.approx(
        sum(pyo.value(model.q_cap["capacitor.c3", ph, 0]) for ph in "abc")
    )
    load = devices["load_data"]
    assert at(load, "load.l3", 2, "p") == pytest.approx(
        sum(pyo.value(model.p_load["load.l3", ph, 2]) for ph in "bc")
    )


@needs_ipopt
@pytest.mark.parametrize(
    "constraint, phase",
    [
        ("pv_constant_q", False),
        ("gen_constant_p", False),
        ("battery_soc_limits", False),
        ("storage", False),
        ("cvr_p_load", True),
        ("capacitor_injection", True),
    ],
)
def test_device_duals_are_keyed_by_device_name(continuous, constraint, phase):
    duals = continuous.get_dual(constraint)
    assert not duals.empty
    assert list(duals.columns[:4]) == ["device_name", "id", "name", "t"]
    assert ("phase" in duals.columns) is phase


# --------------------------------------------------------------------------- #
# Regulators and switched capacitors (MILP)
# --------------------------------------------------------------------------- #


@needs_highs
def test_u_reg_is_device_tap_time(mixed_integer):
    u_reg = mixed_integer.u_reg
    assert list(u_reg.columns) == [
        "device_name",
        "fb",
        "tb",
        "from_name",
        "to_name",
        "t",
        "tap",
        "value",
    ]
    assert set(u_reg.device_name) == {"transformer.reg3ph"}
    assert len(u_reg) == 33 * 4


@needs_highs
def test_reg_taps_one_row_per_device_and_time(mixed_integer):
    taps = mixed_integer.reg_taps
    assert list(taps.columns) == [
        "device_name",
        "fb",
        "tb",
        "from_name",
        "to_name",
        "t",
        "tap",
    ]
    assert len(taps) == 4
    model = mixed_integer.model
    for t in range(4):
        on = [k for k in model.tap_set if pyo.value(model.u_reg["transformer.reg3ph", k, t]) > 0.5]
        assert at(taps, "transformer.reg3ph", t, "tap") == on[0] - 16
    assert mixed_integer.devices["reg_data"].type.unique().tolist() == ["regulator"]


@needs_highs
def test_switched_capacitor_state_per_device(mixed_integer):
    u_cap = mixed_integer.u_cap
    assert list(u_cap.columns) == [*DEVICE_KEYS, "value"]
    cap = mixed_integer.devices["cap_data"]
    assert set(cap.u.unique()) <= {0, 1}
    assert at(cap, "capacitor.c3", 1, "u") == round(at(u_cap, "capacitor.c3", 1))


# --------------------------------------------------------------------------- #
# PowerFlowResult: bus-phase aggregation of the device totals
# --------------------------------------------------------------------------- #


@needs_ipopt
def test_power_flow_result_generation_includes_pv(continuous, gad_case):
    pfr = to_power_flow_result(continuous, gad_case)
    gen = pfr.active_power_generation
    p_pv = at(continuous.p_pv, "pvsystem.pv1", 2)
    for phase in "abc":
        assert bus_value(gen, "675", 2, phase) == pytest.approx(p_pv / 3)
    assert bus_value(gen, "611", 2, "c") == pytest.approx(
        at(continuous.p_gen, "generator.g1", 2)
    )
    q_gen = pfr.reactive_power_generation
    assert bus_value(q_gen, "675", 2, "b") == pytest.approx(
        at(continuous.q_pv, "pvsystem.pv1", 2) / 3
    )


@needs_ipopt
def test_power_flow_result_battery_per_phase(continuous, gad_case):
    pfr = to_power_flow_result(continuous, gad_case)
    p_bat = at(continuous.p_bat, "storage.b1", 1)
    assert bus_value(pfr.battery_active_power, "671", 1, "b") == pytest.approx(p_bat / 3)
    soc = pfr.soc.loc[(pfr.soc.name == "671") & (pfr.soc.t == 1), "value"]
    assert soc.iloc[0] == pytest.approx(at(continuous.soc, "storage.b1", 1))


@needs_ipopt
def test_power_flow_result_loads_and_caps_summed_per_bus_phase(continuous, gad_case):
    pfr = to_power_flow_result(continuous, gad_case)
    model = continuous.model
    expected = sum(pyo.value(model.p_load[d, "a", 0]) for d in ("load.l1", "load.l2"))
    assert bus_value(pfr.active_power_loads, "671", 0, "a") == pytest.approx(expected)
    assert bus_value(pfr.reactive_power_loads, "645", 0, "c") == pytest.approx(
        pyo.value(model.q_load["load.l3", "c", 0])
    )
    expected = sum(
        pyo.value(model.q_cap[d, "a", 0]) for d in ("capacitor.c3", "capacitor.c1")
    )
    assert bus_value(pfr.capacitor_reactive_power, "675", 0, "a") == pytest.approx(
        expected
    )


@needs_ipopt
def test_power_flow_result_without_some_device_types(gad_case):
    """Empty device tables give no rows (and None when no device feeds a field)."""
    gad_case.gen_data = gad_case.gen_data.iloc[0:0]
    gad_case.bat_data = gad_case.bat_data.iloc[0:0]
    model = create_lindist_model(gad_case)
    set_objective(model, loss_objective_rule)
    result = solve(model, "ipopt", duals=False)
    pfr = to_power_flow_result(result, gad_case)
    assert set(pfr.active_power_generation.name) == {"675"}  # PV only
    assert pfr.battery_active_power is None
    assert pfr.soc is None
    assert not {"gen_data", "bat_data"} & set(result.devices)

    gad_case.pv_data = gad_case.pv_data.iloc[0:0]
    model = create_lindist_model(gad_case)
    set_objective(model, loss_objective_rule)
    pfr = to_power_flow_result(solve(model, "ipopt", duals=False), gad_case)
    assert pfr.active_power_generation is None
    assert pfr.reactive_power_generation is None


@needs_highs
def test_power_flow_result_cap_states_weighted_by_phase_rating(mixed_integer, gad_case):
    pfr = to_power_flow_result(mixed_integer, gad_case)
    u3 = at(mixed_integer.u_cap, "capacitor.c3", 0)
    u1 = at(mixed_integer.u_cap, "capacitor.c1", 0)
    # c3: 0.6 over abc -> 0.2 per phase; c1: 0.05 on a.
    assert bus_value(pfr.u_caps, "675", 0, "a") == pytest.approx(
        (0.2 * u3 + 0.05 * u1) / 0.25
    )
    assert bus_value(pfr.u_caps, "675", 0, "b") == pytest.approx(u3)


@needs_highs
def test_power_flow_result_tap_ratios_by_device(mixed_integer, gad_case):
    pfr = to_power_flow_result(mixed_integer, gad_case)
    ratios = pfr.tap_ratios
    assert {"device_name", "t", "tap", "ratio"} <= set(ratios.columns)
    for t in range(4):
        tap = at(mixed_integer.reg_taps, "transformer.reg3ph", t, "tap")
        assert at(ratios, "transformer.reg3ph", t, "ratio") == pytest.approx(
            1 + STEP * tap
        )
    assert pfr.reg_taps is mixed_integer.reg_taps


# --------------------------------------------------------------------------- #
# Setpoints for the validation chain
# --------------------------------------------------------------------------- #


@needs_ipopt
def test_setpoints_per_table_indexed_by_device(continuous):
    setpoints = result_setpoints(continuous, t=1)
    assert set(setpoints) == {"gen_data", "pv_data", "bat_data", "cap_data"}
    assert list(setpoints["gen_data"].columns) == ["p", "q"]
    assert list(setpoints["bat_data"].columns) == ["p", "q"]
    assert list(setpoints["cap_data"].columns) == ["u"]
    assert setpoints["pv_data"].index.tolist() == ["pvsystem.pv1"]
    assert setpoints["pv_data"].at["pvsystem.pv1", "p"] == pytest.approx(
        at(continuous.p_pv, "pvsystem.pv1", 1)
    )
    assert setpoints["bat_data"].at["storage.b1", "q"] == pytest.approx(
        at(continuous.q_bat, "storage.b1", 1)
    )


@needs_highs
def test_setpoints_include_taps_when_controlled(mixed_integer):
    setpoints = result_setpoints(mixed_integer, t=2)
    assert list(setpoints["reg_data"].columns) == ["tap"]
    assert setpoints["reg_data"].at["transformer.reg3ph", "tap"] == at(
        mixed_integer.reg_taps, "transformer.reg3ph", 2, "tap"
    )
    assert setpoints["cap_data"].u.isin([0, 1]).all()


@needs_ipopt
def test_setpoints_feed_the_fbs_adapter(continuous, gad_case):
    setpoints = result_setpoints(continuous, t=3)
    fbs = to_fbs_case(gad_case, 3, setpoints).run_fbs()
    assert fbs.voltages is not None


@needs_ipopt
def test_setpoints_reject_unknown_time_step(continuous):
    with pytest.raises(ValueError, match="time step 7"):
        result_setpoints(continuous, t=7)
