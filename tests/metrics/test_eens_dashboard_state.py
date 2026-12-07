import dataclasses

import pytest

pytest.importorskip("dash")  # distopf.metrics.dashboard needs Dash

from distopf.metrics.dashboard.state import (  # noqa: E402
    default_scenario,
    eens_case_names,
    evaluate,
    load_case_data,
)

CASE = "ieee123_eens"


def test_eens_case_names_lists_cases_with_lengths():
    assert CASE in eens_case_names()
    assert "ieee123_bat" not in eens_case_names()  # no length column


def test_case_keeps_open_switches_as_ties():
    data = load_case_data(CASE)
    open_switches = data.branch_data[data.branch_data["status"] == "OPEN"]
    assert set(open_switches["name"]) == {"sw7", "sw8"}
    assert data.inputs.zones.graph.number_of_edges() == 7  # 5 closed + 2 ties


def test_evaluate_responds_to_soc_and_fault_rate():
    data = load_case_data(CASE)
    base = default_scenario(data)
    full = dataclasses.replace(base, soc_percent={d: 100.0 for d in base.soc_percent})
    empty = dataclasses.replace(base, soc_percent={d: 0.0 for d in base.soc_percent})
    doubled = dataclasses.replace(
        base, fault_rate={z: 2 * r for z, r in base.fault_rate.items()}
    )

    frame = evaluate(data, base)
    assert len(frame) == len(data.inputs.times)
    assert (
        evaluate(data, full)["conditional"] < evaluate(data, empty)["conditional"]
    ).all()
    assert evaluate(data, doubled)["annualized"].to_numpy() == pytest.approx(
        2 * frame["annualized"].to_numpy()
    )


def test_case_has_one_sized_battery_per_loaded_zone():
    # One battery per non-source zone with load: 1.2x and 4 h of the zone's
    # peak load, rounded up to 10 kW / 10 kWh (0.01 p.u. on 1 MVA).
    data = load_case_data(CASE)
    zones = data.inputs.zones
    bus_load = data.bus_data.set_index("id")[["pl_a", "pl_b", "pl_c"]].sum(axis=1)
    zone_load = bus_load.groupby(bus_load.index.map(zones.bus_zone)).sum()
    loaded = [z for z in zones.zones if z != zones.source_zone and zone_load[z] > 0]

    batteries = data.inputs.batteries
    battery_zone = batteries["bus"].map(zones.bus_zone)
    assert sorted(battery_zone) == loaded
    for (_, battery), zone in zip(batteries.iterrows(), battery_zone):
        assert 0 <= battery["p_max"] - 1.2 * zone_load[zone] < 0.01
        assert 0 <= battery["e_max"] - 4.0 * zone_load[zone] < 0.01
