"""Expected Energy Not Served (EENS) at each time step of a DistOPF run.

Method, evaluated at every simulation step t:

* Zones are the pieces of the feeder left after removing switch branches.
  Zones are linked by those switches plus any normally-open tie switches.
* For a fault in zone k:
    - zone k is out for the random repair time D;
    - every other zone is dark for the switching time tau_s (isolation and
      reconfiguration);
    - zones that can still reach the source zone are re-supplied;
    - each other connected group of zones forms an island that runs on its
      pooled battery energy plus available generation. An island with no
      battery cannot form a grid and stays dark.
* The repair time enters only through its survival function S(h) = P(D > h):
  E[ENS] = integral of u(tau) * S(tau) dtau, where u is the power that would
  be unserved if the outage were still ongoing at time tau.
* Results over fault locations, with rate_k = fault_rate_k * length_k:
    - conditional = sum_k rate_k / sum(rate) * ENS_k (p.u.*h per fault)
    - step_risk   = sum_k (1 - exp(-rate_k * dt)) * ENS_k (p.u.*h in this step)
    - annualized  = sum_k rate_k * ENS_k (p.u.*h per year at this state)

All powers are p.u. and energies p.u.*h on the case s_base. Islands are
balanced on total active power; phase imbalance, voltage limits and the
capacity of the re-supply path are ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import networkx as nx
import numpy as np
import pandas as pd
import pyomo.environ as pyo  # type: ignore

HOURS_PER_YEAR = 8760.0
SWING_BUS_TYPES = frozenset(("SWING", "SWING_FREE", "IN"))
ISLAND_MODELS = ("shed", "collapse")


# --------------------------------------------------------------------------- #
# Repair-time survival functions S(h) = P(D > h), h in hours
# --------------------------------------------------------------------------- #
def exponential_survival(mean_h: float) -> Callable[[float], float]:
    """Exponential repair time with the given mean (hours)."""
    return lambda h: math.exp(-max(h, 0.0) / mean_h)


def lognormal_survival(median_h: float, sigma: float) -> Callable[[float], float]:
    """Lognormal repair time with the given median (hours) and log-std sigma."""

    def survival(h: float) -> float:
        if h <= 0:
            return 1.0
        z = (math.log(h) - math.log(median_h)) / (sigma * math.sqrt(2.0))
        return 0.5 * math.erfc(z)

    return survival


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EENSConfig:
    """Reliability assumptions for the EENS calculation.

    fault_rate is in faults per unit length per year, in the same length
    unit as branch_data["length"]: one value for every zone, or a mapping
    zone id -> rate (zones missing from the mapping get 0).
    survival is S(h) = P(repair time > h).
    island_model "shed" serves what storage and generation can cover and sheds
    the rest; "collapse" loses the whole island at the first shortfall.
    cyclic wraps the look-ahead past the last step back to the first (for
    daily profiles); otherwise the last step's values are held.
    """

    fault_rate: float | Mapping[int, float]
    survival: Callable[[float], float]
    horizon_h: float = 24.0
    substep_h: float = 0.25
    switching_time_h: float = 0.0
    island_model: str = "shed"
    cyclic: bool = False

    def __post_init__(self) -> None:
        if self.island_model not in ISLAND_MODELS:
            raise ValueError(f"island_model must be one of {ISLAND_MODELS}")
        if self.substep_h <= 0 or self.horizon_h < self.substep_h:
            raise ValueError("require 0 < substep_h <= horizon_h")
        rates = (
            self.fault_rate.values()
            if isinstance(self.fault_rate, Mapping)
            else [self.fault_rate]
        )
        if any(rate < 0 for rate in rates) or self.switching_time_h < 0:
            raise ValueError("fault rates and switching_time_h must be >= 0")

    def zone_fault_rate(self, zone: int) -> float:
        """Faults per unit length per year in one zone."""
        if isinstance(self.fault_rate, Mapping):
            return float(self.fault_rate.get(zone, 0.0))
        return float(self.fault_rate)


# --------------------------------------------------------------------------- #
# Zones
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ZoneGraph:
    """Protection zones of a feeder.

    bus_zone maps bus id -> zone id. graph has one node per zone and one edge
    per switch (closed or tie) that links two zones. length is the total line
    length inside each zone.
    """

    bus_zone: dict[int, int]
    graph: nx.Graph
    source_zone: int
    length: dict[int, float]

    @property
    def zones(self) -> list[int]:
        return sorted(self.graph.nodes)

    def split(self, faulted: int) -> tuple[frozenset[int], list[frozenset[int]]]:
        """Zones still supplied from the source, and islands, after a fault."""
        remaining = self.graph.subgraph(set(self.graph.nodes) - {faulted})
        supplied: frozenset[int] = frozenset()
        islands = []
        for component in nx.connected_components(remaining):
            if self.source_zone in component:
                supplied = frozenset(component)
            else:
                islands.append(frozenset(component))
        return supplied, sorted(islands, key=min)


def build_zone_graph(
    branch_data: pd.DataFrame,
    bus_data: pd.DataFrame,
    tie_switches: Iterable[tuple[int, int]] = (),
) -> ZoneGraph:
    """Build zones by removing branches with type "switch".

    Every switch row links two zones whatever its status, because any switch
    can be operated during restoration; pass the raw branch_data.csv to keep
    normally-open (status OPEN) switches, which DistOPF drops from
    case.branch_data. tie_switches adds (bus, bus) links not in the table.
    branch_data needs "fb", "tb", "type" and "length" (blank length counts as
    0, e.g. for transformers).
    """
    missing = {"fb", "tb", "type", "length"} - set(branch_data.columns)
    if missing:
        raise ValueError(
            f"branch_data is missing {sorted(missing)}; EENS needs a 'length' "
            "column with line lengths in the same unit as fault_rate"
        )
    lengths = pd.to_numeric(branch_data["length"], errors="raise").fillna(0.0)
    if (lengths < 0).any():
        raise ValueError("branch_data['length'] must be >= 0")
    is_switch = branch_data["type"].astype(str).str.lower() == "switch"
    from_bus = branch_data["fb"].astype(int)
    to_bus = branch_data["tb"].astype(int)

    bus_graph: nx.Graph = nx.Graph()
    bus_graph.add_nodes_from(bus_data["id"].astype(int))
    bus_graph.add_nodes_from(from_bus)
    bus_graph.add_nodes_from(to_bus)
    bus_graph.add_edges_from(zip(from_bus[~is_switch], to_bus[~is_switch]))
    components = sorted(nx.connected_components(bus_graph), key=min)
    bus_zone = {bus: zone for zone, comp in enumerate(components, 1) for bus in comp}

    zone_graph: nx.Graph = nx.Graph()
    zone_graph.add_nodes_from(range(1, len(components) + 1))
    links = list(zip(from_bus[is_switch], to_bus[is_switch])) + list(tie_switches)
    for bus_a, bus_b in links:
        if bus_a not in bus_zone or bus_b not in bus_zone:
            raise ValueError(f"switch ({bus_a}, {bus_b}) references an unknown bus")
        if bus_zone[bus_a] != bus_zone[bus_b]:
            zone_graph.add_edge(bus_zone[bus_a], bus_zone[bus_b])

    length = {zone: 0.0 for zone in zone_graph.nodes}
    for bus, line_length, switch in zip(from_bus, lengths, is_switch):
        if not switch:
            length[bus_zone[bus]] += float(line_length)

    bus_types = bus_data["bus_type"].astype(str).str.upper()
    swing = bus_data.loc[bus_types.isin(SWING_BUS_TYPES), "id"]
    if swing.empty:
        raise ValueError("bus_data has no swing bus")
    return ZoneGraph(bus_zone, zone_graph, bus_zone[int(swing.iloc[0])], length)


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ZoneStorage:
    """Battery totals per zone (arrays ordered like ZoneGraph.zones).

    Energies are p.u.*h, power p.u. Efficiencies are means weighted by usable
    energy range; 1.0 where a zone has no battery.
    """

    e_min: np.ndarray
    e_max: np.ndarray
    p_max: np.ndarray
    eta_charge: np.ndarray
    eta_discharge: np.ndarray

    @classmethod
    def empty(cls, n_zones: int) -> "ZoneStorage":
        return cls(
            e_min=np.zeros(n_zones),
            e_max=np.zeros(n_zones),
            p_max=np.zeros(n_zones),
            eta_charge=np.ones(n_zones),
            eta_discharge=np.ones(n_zones),
        )


def zone_storage(batteries: pd.DataFrame, zones: ZoneGraph) -> ZoneStorage:
    """Pool a battery table (see battery_table) into per-zone totals."""
    n_zones = len(zones.zones)
    storage = ZoneStorage.empty(n_zones)
    if batteries.empty:
        return storage
    column = {zone: i for i, zone in enumerate(zones.zones)}
    cols = np.array([column[zones.bus_zone[int(bus)]] for bus in batteries["bus"]])
    for name in ("e_min", "e_max", "p_max"):
        np.add.at(getattr(storage, name), cols, batteries[name].to_numpy(float))
    usable = (batteries["e_max"] - batteries["e_min"]).to_numpy(float)
    weight = np.zeros(n_zones)
    np.add.at(weight, cols, usable)
    for name in ("eta_charge", "eta_discharge"):
        weighted = np.zeros(n_zones)
        np.add.at(weighted, cols, batteries[name].to_numpy(float) * usable)
        has_range = weight > 0
        getattr(storage, name)[has_range] = weighted[has_range] / weight[has_range]
    return storage


def zone_energy(
    energy: pd.DataFrame, batteries: pd.DataFrame, zones: ZoneGraph
) -> np.ndarray:
    """Sum per-battery energy (rows = steps, columns = device) into zones."""
    out = np.zeros((len(energy), len(zones.zones)))
    column = {zone: i for i, zone in enumerate(zones.zones)}
    bus_by_device = batteries.set_index("device")["bus"]
    for device in energy.columns:
        i = column[zones.bus_zone[int(bus_by_device[device])]]
        out[:, i] += energy[device].to_numpy(dtype=float)
    return out


def island_unserved(
    load: np.ndarray,
    generation: np.ndarray,
    usable_energy: float,
    usable_capacity: float,
    p_max: float,
    eta_charge: float,
    eta_discharge: float,
    substep_h: float,
    island_model: str = "shed",
) -> np.ndarray:
    """Unserved power per substep for one island running on pooled storage.

    usable_energy and usable_capacity are measured above the storage floor.
    Surplus generation charges the storage; anything beyond that is
    curtailed. Without storage the island cannot form a grid and all load is
    unserved.
    """
    if usable_capacity <= 0 or p_max <= 0:
        return load.copy()
    energy = min(max(usable_energy, 0.0), usable_capacity)
    net_load = load - generation
    unserved = np.zeros_like(load)
    for h, net in enumerate(net_load):
        if net >= 0:
            discharge = min(net, p_max, eta_discharge * energy / substep_h)
            energy -= discharge * substep_h / eta_discharge
            shortfall = net - discharge
            if shortfall > 1e-9:
                if island_model == "collapse":
                    unserved[h:] = load[h:]
                    break
                unserved[h] = shortfall
        else:
            room = (usable_capacity - energy) / (eta_charge * substep_h)
            charge = min(-net, p_max, room)
            energy += eta_charge * charge * substep_h
    return unserved


# --------------------------------------------------------------------------- #
# EENS over a time series
# --------------------------------------------------------------------------- #
def _lookahead(
    profile: np.ndarray, step: int, delta_t: float, times_h: np.ndarray, cyclic: bool
) -> np.ndarray:
    """Rows of profile (n_steps, n_zones) at times_h hours after the step start."""
    rows = step + np.floor(times_h / delta_t + 1e-9).astype(int)
    if cyclic:
        rows = rows % len(profile)
    else:
        rows = np.minimum(rows, len(profile) - 1)
    return profile[rows]


def _expected_min(survival: Callable[[float], float], tau_h: float) -> float:
    """E[min(D, tau)] = integral of S(h) from 0 to tau (trapezoid rule)."""
    if tau_h <= 0:
        return 0.0
    grid = np.linspace(0.0, tau_h, 51)
    values = np.array([survival(h) for h in grid])
    return float(((values[1:] + values[:-1]) / 2 * np.diff(grid)).sum())


def eens_series(
    zones: ZoneGraph,
    load: np.ndarray,
    generation: np.ndarray,
    storage: ZoneStorage,
    stored_energy: np.ndarray,
    delta_t: float,
    config: EENSConfig,
    steps: Sequence[int] | None = None,
) -> pd.DataFrame:
    """EENS at each step position in steps (default: every step).

    load, generation (available, before curtailment) and stored_energy are
    (n_steps, n_zones) arrays with columns ordered like zones.zones.
    stored_energy is the battery energy (p.u.*h) at the start of each step.

    Returns one row per step (index = step position) with conditional,
    step_risk, annualized and the ENS for each fault zone (ens_fault_zone_<k>).
    """
    zone_ids = zones.zones
    shape = (load.shape[0], len(zone_ids))
    for name, array in (
        ("load", load),
        ("generation", generation),
        ("stored_energy", stored_energy),
    ):
        if array.shape != shape:
            raise ValueError(f"{name} has shape {array.shape}, expected {shape}")

    rates = np.array([config.zone_fault_rate(z) * zones.length[z] for z in zone_ids])
    if rates.sum() <= 0:
        raise ValueError("total fault rate is zero; check fault_rate and line lengths")
    column = {zone: i for i, zone in enumerate(zone_ids)}
    splits = {zone: zones.split(zone) for zone in zone_ids}

    d, tau_s = config.substep_h, config.switching_time_h
    midpoints = (np.arange(int(round(config.horizon_h / d))) + 0.5) * d
    weight_fault = np.array([config.survival(h) for h in midpoints])
    weight_island = np.array([config.survival(tau_s + h) for h in midpoints])
    switch_hours = _expected_min(config.survival, tau_s)
    step_probability = 1 - np.exp(-rates * delta_t / HOURS_PER_YEAR)

    steps = range(shape[0]) if steps is None else steps
    usable_range = storage.e_max - storage.e_min
    rows = []
    for step in steps:
        load_fault = _lookahead(load, step, delta_t, midpoints, config.cyclic)
        load_island = _lookahead(load, step, delta_t, tau_s + midpoints, config.cyclic)
        gen_island = _lookahead(
            generation, step, delta_t, tau_s + midpoints, config.cyclic
        )
        usable = np.maximum(stored_energy[step] - storage.e_min, 0.0)

        ens = np.zeros(len(zone_ids))
        for i, faulted in enumerate(zone_ids):
            _, islands = splits[faulted]
            total = float((load_fault[:, i] * weight_fault).sum() * d)
            total += switch_hours * float(load[step].sum() - load[step, i])
            for island in islands:
                cols = [column[z] for z in island]
                weight = usable_range[cols] if usable_range[cols].sum() > 0 else None
                unserved = island_unserved(
                    load_island[:, cols].sum(axis=1),
                    gen_island[:, cols].sum(axis=1),
                    usable_energy=float(usable[cols].sum()),
                    usable_capacity=float(usable_range[cols].sum()),
                    p_max=float(storage.p_max[cols].sum()),
                    eta_charge=float(
                        np.average(storage.eta_charge[cols], weights=weight)
                    ),
                    eta_discharge=float(
                        np.average(storage.eta_discharge[cols], weights=weight)
                    ),
                    substep_h=d,
                    island_model=config.island_model,
                )
                total += float((unserved * weight_island).sum() * d)
            ens[i] = total

        row = {
            "conditional": float(rates @ ens / rates.sum()),
            "step_risk": float(step_probability @ ens),
            "annualized": float(rates @ ens),
        }
        row.update({f"ens_fault_zone_{z}": ens[column[z]] for z in zone_ids})
        rows.append(row)
    return pd.DataFrame(rows, index=list(steps))


# --------------------------------------------------------------------------- #
# DistOPF (Pyomo) adapters
# --------------------------------------------------------------------------- #
def _time_positions(model: Any) -> dict[Any, int]:
    return {t: i for i, t in enumerate(model.time_set)}


def zone_load(model: Any, zones: ZoneGraph) -> np.ndarray:
    """Scheduled active load per zone and step from a Pyomo model (p_load_nom)."""
    times = _time_positions(model)
    column = {zone: i for i, zone in enumerate(zones.zones)}
    out = np.zeros((len(times), len(column)))
    for (bus, _, t), value in model.p_load_nom.extract_values().items():
        out[times[t], column[zones.bus_zone[bus]]] += value
    return out


def zone_generation(model: Any, zones: ZoneGraph) -> np.ndarray:
    """Available generator active power per zone and step (gen_p_available)."""
    times = _time_positions(model)
    column = {zone: i for i, zone in enumerate(zones.zones)}
    out = np.zeros((len(times), len(column)))
    if not hasattr(model, "gen_p_available"):
        return out
    for (device, _, t), value in model.gen_p_available.extract_values().items():
        bus = model.gen_bus_by_device[device]
        out[times[t], column[zones.bus_zone[bus]]] += value
    return out


BATTERY_COLUMNS = [
    "device",
    "bus",
    "e_min",
    "e_max",
    "start_energy",
    "p_max",
    "eta_charge",
    "eta_discharge",
]


def battery_table(model: Any) -> pd.DataFrame:
    """One row per battery of a Pyomo model, with energies in p.u.*h.

    soc_min (min_soc), soc_max (max_soc) and start_soc are fractions of
    energy_capacity; p_max is the total power rating (s_max) over all phases.
    """
    rows = []
    for device in getattr(model, "bat_set", []):
        capacity = pyo.value(model.energy_capacity[device])
        p_max = sum(
            pyo.value(model.s_bat_rated[device, phase])
            for phase in model.bat_phases_by_device[device]
        )
        rows.append(
            dict(
                device=device,
                bus=int(model.bat_bus_by_device[device]),
                e_min=pyo.value(model.soc_min[device]) * capacity,
                e_max=pyo.value(model.soc_max[device]) * capacity,
                start_energy=pyo.value(model.start_soc[device]) * capacity,
                p_max=p_max,
                eta_charge=pyo.value(model.charge_efficiency[device]),
                eta_discharge=pyo.value(model.discharge_efficiency[device]),
            )
        )
    return pd.DataFrame(rows, columns=BATTERY_COLUMNS)


def stored_energy_by_step(model: Any) -> pd.DataFrame:
    """Battery energy (p.u.*h) at the START of each step of a solved model.

    soc is a fraction of energy_capacity and soc[t] is the end-of-step value,
    so step t starts at soc[t-1] and the first step starts at start_soc.
    Rows = step positions, columns = device.
    """
    times = list(model.time_set)
    data = {}
    for device in getattr(model, "bat_set", []):
        capacity = pyo.value(model.energy_capacity[device])
        fractions = [pyo.value(model.start_soc[device])]
        fractions += [pyo.value(model.soc[device, t]) for t in times[:-1]]
        data[device] = [fraction * capacity for fraction in fractions]
    return pd.DataFrame(data, index=range(len(times)))


@dataclass(frozen=True)
class EENSInputs:
    """Everything the EENS calculation needs from a case except stored energy."""

    zones: ZoneGraph
    times: list[Any]
    delta_t: float
    load: np.ndarray
    generation: np.ndarray
    batteries: pd.DataFrame

    def evaluate(
        self,
        energy: pd.DataFrame,
        config: EENSConfig,
        steps: Sequence[int] | None = None,
    ) -> pd.DataFrame:
        """EENS for start-of-step battery energies.

        energy has one row per step position and one column per battery
        device (p.u.*h). The result is indexed by time step "t".
        """
        frame = eens_series(
            self.zones,
            self.load,
            self.generation,
            zone_storage(self.batteries, self.zones),
            zone_energy(energy, self.batteries, self.zones),
            self.delta_t,
            config,
            steps=steps,
        )
        frame.index = pd.Index([self.times[i] for i in frame.index], name="t")
        return frame

    def constant_energy(self, energy_by_device: dict[Any, float]) -> pd.DataFrame:
        """Energy frame with the same stored energy at every step."""
        rows = [energy_by_device] * len(self.times)
        return pd.DataFrame(rows, columns=list(self.batteries["device"]))


def eens_inputs(
    case: Any,
    model: Any = None,
    branch_data: pd.DataFrame | None = None,
    tie_switches: Iterable[tuple[int, int]] = (),
) -> EENSInputs:
    """Collect zones, loads, available generation and batteries for EENS.

    model defaults to case.to_pyomo_model() (built, not solved). branch_data
    defaults to case.branch_data, which has open switches removed; pass the
    raw branch_data.csv to keep normally-open switches as ties.
    """
    model = case.to_pyomo_model() if model is None else model
    branches = case.branch_data if branch_data is None else branch_data
    zones = build_zone_graph(branches, case.bus_data, tie_switches)
    return EENSInputs(
        zones=zones,
        times=list(model.time_set),
        delta_t=float(pyo.value(model.delta_t)),
        load=zone_load(model, zones),
        generation=zone_generation(model, zones),
        batteries=battery_table(model),
    )


def compute_eens(
    result: Any,
    config: EENSConfig,
    branch_data: pd.DataFrame | None = None,
    tie_switches: Iterable[tuple[int, int]] = (),
) -> pd.DataFrame:
    """EENS at every step of a Pyomo OPF result (run_opf(..., wrapper="pyomo")).

    Branch data must have a "length" column. Returns one row per time step
    (index "t") in p.u.*h; multiply by s_base / 1e3 for kWh.
    """
    model, case = result.model, result.case
    if model is None or case is None or not hasattr(model, "p_load_nom"):
        raise ValueError("compute_eens needs a result from the Pyomo backend")
    inputs = eens_inputs(case, model, branch_data, tie_switches)
    return inputs.evaluate(stored_energy_by_step(model), config)
