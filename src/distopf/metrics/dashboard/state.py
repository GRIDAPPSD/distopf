"""Data layer for the EENS dashboard: load a case once, re-evaluate on demand.

No Dash imports here, so this module is testable without the dashboard extra.
Energies are reported in kWh (p.u.*h * s_base / 1e3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

import distopf as opf
from distopf.metrics.eens import (
    ISLAND_MODELS,
    EENSConfig,
    EENSInputs,
    eens_inputs,
    exponential_survival,
    lognormal_survival,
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


def evaluate(data: CaseData, scenario: Scenario) -> pd.DataFrame:
    """EENS at every step in kWh: conditional (kWh per fault), step_risk,
    annualized (kWh/yr) and ens_fault_zone_<k> (kWh if zone k faults)."""
    frame = data.inputs.evaluate(
        battery_energy(data, scenario.soc_percent), eens_config(scenario)
    )
    return frame * data.kwh_per_pu
