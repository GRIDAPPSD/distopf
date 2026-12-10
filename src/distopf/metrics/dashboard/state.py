"""Data layer for the EENS dashboard: load a case once, re-evaluate on demand.

No Dash imports here, so this module is testable without the dashboard extra.
Energies are reported in kWh (p.u.*h * s_base / 1e3).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

import distopf as opf
from distopf.metrics.eens import (
    HOURS_PER_YEAR,
    ISLAND_MODELS,
    EENSConfig,
    EENSInputs,
    eens_inputs,
    exponential_survival,
    lognormal_survival,
    switching_hours,
    zone_energy,
    zone_storage,
)

REPAIR_DISTRIBUTIONS = ("exponential", "lognormal")
MAX_STEPS = 24  # model build time grows with steps; 24 covers a daily profile
SUBSTEP_H = 0.25


def eens_case_names() -> list[str]:
    """Built-in CSV cases whose branch_data.csv has a 'length' column."""
    names = []
    for case_dir in sorted((opf.CASES_DIR / "csv").iterdir()):
        branch_file = case_dir / "branch_data.csv"
        if branch_file.exists() and "length" in pd.read_csv(branch_file, nrows=0):
            names.append(case_dir.name)
    return names


@dataclass(frozen=True)
class CaseData:
    """One case prepared for EENS.

    branch_data is the raw branch_data.csv, so it still holds normally-open
    switches (status OPEN) that DistOPF drops when it builds a case.
    """

    name: str
    inputs: EENSInputs
    bus_data: pd.DataFrame
    branch_data: pd.DataFrame
    kwh_per_pu: float


@lru_cache(maxsize=8)
def load_case_data(name: str) -> CaseData:
    """Load a built-in case and build its EENS inputs (cached per name)."""
    path = opf.CASES_DIR / "csv" / name
    branch_data = pd.read_csv(path / "branch_data.csv")
    schedules = path / "schedules.csv"
    n_steps = len(pd.read_csv(schedules)) if schedules.exists() else 1
    case = opf.create_case(path, n_steps=max(1, min(n_steps, MAX_STEPS)))
    return CaseData(
        name=name,
        inputs=eens_inputs(case, branch_data=branch_data),
        bus_data=case.bus_data,
        branch_data=branch_data,
        kwh_per_pu=float(case.bus_data["s_base"].iloc[0]) / 1e3,
    )


@dataclass(frozen=True)
class Scenario:
    """Everything the user can change in the dashboard.

    soc_percent: battery device -> % of its usable range (min_soc..max_soc).
    fault_rate: zone id -> faults per length unit per year.
    repair_time_h: mean (exponential) or median (lognormal) repair time.
    """

    soc_percent: dict[str, float] = field(default_factory=dict)
    fault_rate: dict[int, float] = field(default_factory=dict)
    repair_distribution: str = "exponential"
    repair_time_h: float = 4.0
    repair_sigma: float = 0.8
    switching_time_h: float = 0.5
    island_model: str = "shed"

    def __post_init__(self) -> None:
        if self.repair_distribution not in REPAIR_DISTRIBUTIONS:
            raise ValueError(
                f"repair_distribution must be one of {REPAIR_DISTRIBUTIONS}"
            )
        if self.island_model not in ISLAND_MODELS:
            raise ValueError(f"island_model must be one of {ISLAND_MODELS}")
        if self.repair_time_h <= 0 or self.repair_sigma <= 0:
            raise ValueError("repair_time_h and repair_sigma must be > 0")


def default_scenario(data: CaseData, fault_rate: float = 0.1) -> Scenario:
    """Batteries at their case start_soc, one fault rate for every zone."""
    batteries = data.inputs.batteries
    usable = batteries["e_max"] - batteries["e_min"]
    start = (batteries["start_energy"] - batteries["e_min"]) / usable.where(usable > 0)
    soc = dict(zip(batteries["device"], (100 * start.fillna(0.0)).round(1)))
    return Scenario(
        soc_percent=soc,
        fault_rate={zone: fault_rate for zone in data.inputs.zones.zones},
    )


def eens_config(scenario: Scenario) -> EENSConfig:
    """EENSConfig for a scenario; the look-ahead covers the repair-time tail."""
    if scenario.repair_distribution == "exponential":
        survival = exponential_survival(scenario.repair_time_h)
    else:
        survival = lognormal_survival(scenario.repair_time_h, scenario.repair_sigma)
    return EENSConfig(
        fault_rate=scenario.fault_rate,
        survival=survival,
        horizon_h=max(24.0, 8 * scenario.repair_time_h),
        substep_h=SUBSTEP_H,
        switching_time_h=scenario.switching_time_h,
        island_model=scenario.island_model,
        cyclic=True,
    )


def battery_energy(data: CaseData, soc_percent: dict[str, float]) -> pd.DataFrame:
    """Start-of-step energy per battery, held constant over all steps."""
    batteries = data.inputs.batteries
    energy = {}
    for device, e_min, e_max in batteries[["device", "e_min", "e_max"]].itertuples(
        index=False
    ):
        fraction = min(max(soc_percent.get(device, 0.0), 0.0), 100.0) / 100
        energy[device] = e_min + fraction * (e_max - e_min)
    return data.inputs.constant_energy(energy)


def evaluate(
    data: CaseData, scenario: Scenario, steps: list[int] | None = None
) -> pd.DataFrame:
    """EENS in kWh at every step (or only at the step positions in steps):
    conditional (kWh per fault), step_risk, annualized (kWh/yr),
    ens_fault_zone_<k> (kWh if zone k faults), ens_at_zone_<k> (kWh lost at
    zone k this step) and load_energy_zone_<k> (zone k's load energy, kWh)."""
    frame = data.inputs.evaluate(
        battery_energy(data, scenario.soc_percent), eens_config(scenario), steps=steps
    )
    return frame * data.kwh_per_pu


def empty_batteries(scenario: Scenario) -> Scenario:
    """The scenario with every battery at 0% SOC: the worst case, since stored
    energy can only lower the energy not served."""
    return dataclasses.replace(
        scenario, soc_percent={device: 0.0 for device in scenario.soc_percent}
    )


@dataclass(frozen=True)
class MathDetail:
    """Every intermediate value behind the KPIs at one time step.

    zones has one row per fault zone (index = zone id) with columns:
    length_km, rate_per_km (faults/km/yr), faults_per_year (lambda_k),
    share (lambda_k / total), step_probability (chance of a fault in zone k
    during this step), outage_kwh, switching_kwh, island_kwh and ens_kwh
    (the terms of ENS_k), conditional_kwh, annualized_kwh and step_risk_kwh
    (zone k's contribution to each KPI) and scope (text: what is re-supplied
    and which islands form).

    loss[k, j] (kWh) is the energy lost at zone j's customers when zone k
    faults; its row sums are ens_kwh. eens_at_zone[j] = sum_k P_k * loss[k, j]
    (kWh in this step) sums to the step risk. load_kwh[j] is zone j's load
    energy in this step.
    """

    time_step: object
    delta_t_h: float
    switching_h: float
    total_length_km: float
    total_faults_per_year: float
    zones: pd.DataFrame
    loss: pd.DataFrame
    eens_at_zone: pd.Series
    load_kwh: pd.Series


def _zone_set(zone_ids) -> str:
    return "{" + ", ".join(str(zone) for zone in sorted(zone_ids)) + "}"


def _fault_scope(data: CaseData, usable_kwh: dict[int, float], fault_zone: int) -> str:
    """What happens to the other zones when fault_zone faults."""
    supplied, islands = data.inputs.zones.split(fault_zone)
    parts = []
    if supplied:
        parts.append(f"re-supplied {_zone_set(supplied)}")
    for island in islands:
        energy = sum(usable_kwh[zone] for zone in island)
        battery = f"{energy:,.0f} kWh usable" if energy > 0 else "no usable battery"
        parts.append(f"island {_zone_set(island)} ({battery})")
    return "; ".join(parts) if parts else "nothing else connected"


def math_detail(data: CaseData, scenario: Scenario, step: int) -> MathDetail:
    """Intermediate values of the EENS calculation at time step position step."""
    config = eens_config(scenario)
    inputs = data.inputs
    zones = inputs.zones
    energy = battery_energy(data, scenario.soc_percent)
    matrices = {
        name: matrix * data.kwh_per_pu
        for name, matrix in inputs.loss_matrices(energy, config, step).items()
    }
    loss = sum(matrices.values())

    storage = zone_storage(inputs.batteries, zones)
    stored = zone_energy(energy, inputs.batteries, zones)[step]
    usable = (stored - storage.e_min).clip(min=0.0) * data.kwh_per_pu
    usable_kwh = dict(zip(zones.zones, usable))

    length = pd.Series(zones.length).loc[zones.zones]
    rate_per_km = pd.Series(scenario.fault_rate).reindex(zones.zones).fillna(0.0)
    faults_per_year = rate_per_km * length
    total = float(faults_per_year.sum())
    share = faults_per_year / total
    step_probability = 1 - np.exp(-faults_per_year * inputs.delta_t / HOURS_PER_YEAR)

    ens = loss.sum(axis=1)
    frame = pd.DataFrame(
        {
            "length_km": length,
            "rate_per_km": rate_per_km,
            "faults_per_year": faults_per_year,
            "share": share,
            "step_probability": step_probability,
            "outage_kwh": matrices["outage"].sum(axis=1),
            "switching_kwh": matrices["switching"].sum(axis=1),
            "island_kwh": matrices["island"].sum(axis=1),
            "ens_kwh": ens,
            "conditional_kwh": share * ens,
            "annualized_kwh": faults_per_year * ens,
            "step_risk_kwh": step_probability * ens,
            "scope": [_fault_scope(data, usable_kwh, zone) for zone in zones.zones],
        }
    )
    return MathDetail(
        time_step=inputs.times[step],
        delta_t_h=inputs.delta_t,
        switching_h=switching_hours(config),
        total_length_km=float(length.sum()),
        total_faults_per_year=total,
        zones=frame,
        loss=loss,
        eens_at_zone=step_probability @ loss,
        load_kwh=pd.Series(
            inputs.load[step] * inputs.delta_t * data.kwh_per_pu, index=zones.zones
        ),
    )
