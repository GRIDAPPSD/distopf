import math

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import distopf as opf
from distopf.metrics import (
    EENSConfig,
    ZoneGraph,
    ZoneStorage,
    build_zone_graph,
    compute_eens,
    eens_inputs,
    eens_series,
    exponential_survival,
    stored_energy_by_step,
)


def chain_zones(n_zones: int) -> ZoneGraph:
    """Zones 1 - 2 - ... - n, zone 1 holds the source, 1 length unit each."""
    graph = nx.path_graph(range(1, n_zones + 1))
    return ZoneGraph(
        bus_zone={z: z for z in graph.nodes},
        graph=graph,
        source_zone=1,
        length={z: 1.0 for z in graph.nodes},
    )


def battery_in_zone(
    n_zones: int, zone: int, capacity: float, p_max: float
) -> ZoneStorage:
    storage = ZoneStorage.empty(n_zones)
    storage.e_max[zone - 1] = capacity
    storage.p_max[zone - 1] = p_max
    return storage


@pytest.mark.parametrize("island_model", ["shed", "collapse"])
def test_island_matches_closed_form(island_model):
    # Fault in source zone 1 leaves zone 2 islanded with constant load 1.0,
    # PV 0.5 and usable energy 1.0, so the battery lasts T = 1.0 / 0.5 = 2 h.
    # Exponential repair time (mean r): shed ENS = n r e^(-T/r),
    # collapse ENS = P r e^(-T/r).
    r, energy = 2.0, 1.0
    zones = chain_zones(2)
    load = np.array([[0.0, 1.0]])
    generation = np.array([[0.0, 0.5]])
    stored = np.array([[0.0, energy]])
    config = EENSConfig(
        fault_rate=1.0,
        survival=exponential_survival(r),
        horizon_h=20 * r,
        substep_h=0.005,
        island_model=island_model,
    )
    frame = eens_series(
        zones,
        load,
        generation,
        battery_in_zone(2, 2, energy, 10.0),
        stored,
        1.0,
        config,
    )
    served_power = 0.5 if island_model == "shed" else 1.0
    expected = served_power * r * math.exp(-(energy / 0.5) / r)
    assert frame.loc[0, "ens_fault_zone_1"] == pytest.approx(expected, rel=1e-2)


def test_eens_decreases_with_stored_energy_and_pv():
    zones = chain_zones(3)
    steps = 4
    load = np.full((steps, 3), 0.3)
    storage = battery_in_zone(3, 3, capacity=1.0, p_max=0.5)
    config = EENSConfig(
        fault_rate=0.1, survival=exponential_survival(3.0), switching_time_h=0.25
    )

    def conditional(energy: float, pv: float) -> np.ndarray:
        stored = np.zeros((steps, 3))
        stored[:, 2] = energy
        generation = np.full((steps, 3), pv)
        frame = eens_series(zones, load, generation, storage, stored, 1.0, config)
        return frame["conditional"].to_numpy()

    assert np.all(conditional(1.0, 0.0) < conditional(0.2, 0.0))
    assert np.all(conditional(0.2, 0.2) < conditional(0.2, 0.0))
    # Zone 2 has no battery, so islands without zone 3 stay dark: still > 0.
    assert np.all(conditional(1.0, 0.3) > 0)


def three_zone_feeder() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Buses 1-2 | switch | 3-4 | switch | 5-6, bus 1 is the swing bus."""
    branch = pd.DataFrame(
        {
            "fb": [1, 2, 3, 4, 5],
            "tb": [2, 3, 4, 5, 6],
            "type": ["line", "switch", "line", "switch", "line"],
            "length": [1.0, np.nan, 2.0, np.nan, 3.0],
        }
    )
    bus = pd.DataFrame({"id": [1, 2, 3, 4, 5, 6], "bus_type": ["SWING"] + ["PQ"] * 5})
    return branch, bus


def test_build_zone_graph_and_tie_switch():
    branch, bus = three_zone_feeder()
    radial = build_zone_graph(branch, bus)
    assert radial.zones == [1, 2, 3]
    assert radial.source_zone == 1
    assert radial.length == {1: 1.0, 2: 2.0, 3: 3.0}
    assert radial.split(2) == (frozenset({1}), [frozenset({3})])

    tied = build_zone_graph(branch, bus, tie_switches=[(2, 5)])
    assert tied.split(2) == (frozenset({1, 3}), [])

    # A normally-open switch row in branch_data is a tie too.
    open_row = pd.DataFrame(
        {"fb": [2], "tb": [5], "type": ["switch"], "length": [np.nan]}
    )
    with_open = build_zone_graph(pd.concat([branch, open_row]), bus)
    assert with_open.split(2) == tied.split(2)

    # Without storage the island is dark, so the tie lowers ENS for a zone-2 fault.
    load = np.array([[0.1, 0.2, 0.3]])
    zeros = np.zeros_like(load)
    config = EENSConfig(fault_rate=0.1, survival=exponential_survival(2.0))
    radial_ens, tied_ens = (
        eens_series(z, load, zeros, ZoneStorage.empty(3), zeros, 1.0, config)
        for z in (radial, tied)
    )
    assert tied_ens.loc[0, "ens_fault_zone_2"] < radial_ens.loc[0, "ens_fault_zone_2"]


def test_missing_length_column_raises():
    branch, bus = three_zone_feeder()
    with pytest.raises(ValueError, match="length"):
        build_zone_graph(branch.drop(columns="length"), bus)


def ieee123_bat_case(n_steps: int):
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_bat", n_steps=n_steps)
    case.branch_data["length"] = np.where(case.branch_data["type"] == "line", 1.0, 0.0)
    return case


def test_eens_inputs_without_solving():
    inputs = eens_inputs(ieee123_bat_case(n_steps=4))
    batteries = inputs.batteries.set_index("bus")
    # min_soc/max_soc/start_soc (0, 1, 0.5) are fractions of energy_capacity 1.2.
    energies = batteries.loc[54, ["e_min", "e_max", "start_energy"]].tolist()
    assert energies == pytest.approx([0.0, 1.2, 0.6])
    assert batteries.loc[54, "p_max"] == pytest.approx(0.4)

    config = EENSConfig(fault_rate=0.1, survival=exponential_survival(4.0))
    empty = inputs.evaluate(
        inputs.constant_energy({d: 0.0 for d in batteries.device}), config
    )
    full = inputs.evaluate(
        inputs.constant_energy({d: 1.0 for d in batteries.device}), config
    )
    assert list(full.index) == inputs.times
    assert (full["conditional"] < empty["conditional"]).all()


@pytest.mark.integration
def test_compute_eens_on_pyomo_result():
    result = ieee123_bat_case(n_steps=3).run_opf("loss", wrapper="pyomo")
    config = EENSConfig(fault_rate=0.1, survival=exponential_survival(4.0), cyclic=True)

    frame = compute_eens(result, config)

    assert list(frame.index) == [0, 1, 2]
    assert frame.filter(like="ens_fault_zone_").shape[1] == 7  # 6 switches, radial
    assert np.isfinite(frame.to_numpy()).all()
    assert (frame["conditional"] > 0).all()
    energy = stored_energy_by_step(result.model)
    # start_soc 0.5 of energy_capacity 1.2 and 1.5.
    assert energy.iloc[0].tolist() == pytest.approx([0.6, 0.75])


def test_per_zone_fault_rates():
    zones = chain_zones(3)
    load = np.full((1, 3), 0.2)
    zeros = np.zeros_like(load)

    def frame(rate):
        config = EENSConfig(fault_rate=rate, survival=exponential_survival(2.0))
        return eens_series(zones, load, zeros, ZoneStorage.empty(3), zeros, 1.0, config)

    uniform = frame(0.1)
    mapped = frame({1: 0.1, 2: 0.1, 3: 0.1})
    pd.testing.assert_frame_equal(uniform, mapped)
    only_leaf = frame({3: 0.1})
    assert only_leaf.loc[0, "conditional"] == pytest.approx(
        only_leaf.loc[0, "ens_fault_zone_3"]
    )
