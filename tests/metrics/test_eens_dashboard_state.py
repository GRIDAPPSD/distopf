import dataclasses

import pytest

pytest.importorskip("dash")  # distopf.metrics.dashboard needs Dash

from distopf.metrics.dashboard.state import (  # noqa: E402
    default_scenario,
    eens_case_names,
    empty_batteries,
    evaluate,
    load_case_data,
    math_detail,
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


@pytest.mark.parametrize("island_model", ["shed", "collapse"])
def test_math_detail_reproduces_the_kpis(island_model):
    data = load_case_data(CASE)
    scenario = dataclasses.replace(default_scenario(data), island_model=island_model)
    frame = evaluate(data, scenario)
    step = 7
    detail = math_detail(data, scenario, step)
    zones = detail.zones

    assert list(zones.index) == data.inputs.zones.zones
    assert zones["share"].sum() == pytest.approx(1.0)
    assert detail.total_faults_per_year == pytest.approx(zones["faults_per_year"].sum())
    terms = zones[["outage_kwh", "switching_kwh", "island_kwh"]].sum(axis=1)
    assert terms.to_numpy() == pytest.approx(zones["ens_kwh"].to_numpy())
    for zone in zones.index:
        assert zones.loc[zone, "ens_kwh"] == pytest.approx(
            frame.iloc[step][f"ens_fault_zone_{zone}"]
        )
    for column, kpi in [
        ("conditional_kwh", "conditional"),
        ("annualized_kwh", "annualized"),
        ("step_risk_kwh", "step_risk"),
    ]:
        assert zones[column].sum() == pytest.approx(frame.iloc[step][kpi])


@pytest.mark.parametrize("island_model", ["shed", "collapse"])
def test_system_eens_is_the_sum_of_zone_eens(island_model):
    data = load_case_data(CASE)
    scenario = dataclasses.replace(default_scenario(data), island_model=island_model)
    frame = evaluate(data, scenario)
    step = 11
    detail = math_detail(data, scenario, step)

    assert detail.eens_at_zone.sum() == pytest.approx(frame.iloc[step]["step_risk"])
    zone_columns = [f"ens_at_zone_{z}" for z in data.inputs.zones.zones]
    assert frame.iloc[step][zone_columns].to_numpy() == pytest.approx(
        detail.eens_at_zone.to_numpy()
    )
    # Each fault's row of the loss matrix adds up to the ENS of that fault.
    assert detail.loss.sum(axis=1).to_numpy() == pytest.approx(
        detail.zones["ens_kwh"].to_numpy()
    )
    # A zone with no load loses nothing.
    no_load = detail.load_kwh[detail.load_kwh == 0].index
    assert (detail.eens_at_zone[no_load] == 0).all()


def test_math_detail_scope_names_islands():
    data = load_case_data(CASE)
    detail = math_detail(data, default_scenario(data), 0)
    assert all(
        "re-supplied" in text or "island" in text for text in detail.zones["scope"]
    )


def test_evaluate_one_step_matches_the_full_run():
    data = load_case_data(CASE)
    scenario = default_scenario(data)
    full = evaluate(data, scenario)
    single = evaluate(data, scenario, steps=[5])
    assert list(single.index) == [full.index[5]]
    assert single.iloc[0].to_numpy() == pytest.approx(full.iloc[5].to_numpy())


def test_empty_batteries_is_the_worst_case_for_every_zone():
    data = load_case_data(CASE)
    scenario = default_scenario(data)
    worst = evaluate(data, empty_batteries(scenario), steps=[9]).iloc[0]
    current = evaluate(data, scenario, steps=[9]).iloc[0]
    zone_columns = [f"ens_at_zone_{z}" for z in data.inputs.zones.zones]
    assert (worst[zone_columns] >= current[zone_columns] - 1e-12).all()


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
