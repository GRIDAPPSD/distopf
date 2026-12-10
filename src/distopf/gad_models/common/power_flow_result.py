"""Convert a solved gad_models result into the package-wide ``PowerFlowResult``.

The result's device frames (keyed by ``device_name``) are aggregated to buses,
with one column per phase:

* generator, PV and battery totals are split equally over the device's phases
  (total / n per phase), then summed per bus-phase;
* load and capacitor powers are already per phase and are summed;
* capacitor states (``u_cap`` copied onto each phase of its device, ``z_cap``)
  are averaged per bus-phase, weighted by the phase rating ``q / n``;
* ``p_charge``, ``p_discharge`` are summed and ``soc`` is averaged (weighted
  by ``energy_capacity``) per bus, in a ``value`` column.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
import pyomo.environ as pyo  # type: ignore

from distopf.gad_models.common.device_data import reg_tap_step
from distopf.gad_models.common.results import DEVICE_KEYS, PHASES
from distopf.results import PowerFlowResult

BUS_KEYS = ["id", "name", "t"]
_DIAGONAL_PAIRS = {"aa": "a", "bb": "b", "cc": "c", "s1s1": "s1", "s2s2": "s2"}


def to_power_flow_result(
    raw: Any,
    case: Any,
    *,
    solver: str = "",
    current_angles: Optional[pd.DataFrame] = None,
) -> PowerFlowResult:
    """Build a ``PowerFlowResult`` from a solved ``PyoResult``.

    Device-level variables are aggregated to bus-phases (see the module
    docstring), regulator taps are converted to ratios and squared currents
    to magnitudes.

    Parameters
    ----------
    raw : PyoResult
        Result returned by ``solve``.
    case : GadCase
        Case the model was built from (regulator tap steps).
    solver : str
        Solver name stored on the result.
    current_angles : DataFrame, optional
        Branch current angles (degrees), e.g. from an FBS warm start.

    Examples
    --------
    >>> raw = solve(model, "ipopt")
    >>> result = to_power_flow_result(raw, case, solver="ipopt")
    >>> result.plot_network()
    """
    model = raw.model
    reg_taps = getattr(raw, "reg_taps", None)

    def injections(kind: str) -> Optional[pd.DataFrame]:
        """Generator plus PV ``kind`` ("p" or "q") per bus-phase."""
        parts = [
            split_over_phases(frame, getattr(model, f"{prefix}_phases_by_device"))
            for prefix in ("gen", "pv")
            if (frame := device_frame(raw, f"{kind}_{prefix}")) is not None
        ]
        return sum_per_bus(pd.concat(parts, ignore_index=True)) if parts else None

    def battery(variable: str) -> Optional[pd.DataFrame]:
        frame = device_frame(raw, variable)
        if frame is None:
            return None
        return sum_per_bus(split_over_phases(frame, model.bat_phases_by_device))

    def summed(variable: str) -> Optional[pd.DataFrame]:
        frame = device_frame(raw, variable)
        return None if frame is None else sum_per_bus(frame)

    return PowerFlowResult(
        voltages=raw.voltages,
        active_power_flows=raw.p_flow,
        reactive_power_flows=raw.q_flow,
        currents=currents_from_l_flow(getattr(raw, "l_flow", None)),
        current_angles=current_angles,
        active_power_generation=injections("p"),
        reactive_power_generation=injections("q"),
        active_power_loads=summed("p_load"),
        reactive_power_loads=summed("q_load"),
        capacitor_reactive_power=summed("q_cap"),
        tap_ratios=tap_ratios(reg_taps, case.reg_data),
        reg_taps=reg_taps,
        u_caps=capacitor_states(raw, "u_cap"),
        z_caps=capacitor_states(raw, "z_cap"),
        battery_active_power=battery("p_bat"),
        battery_reactive_power=battery("q_bat"),
        p_charge=summed("p_charge"),
        p_discharge=summed("p_discharge"),
        soc=state_of_charge(raw),
        dual_power_balance_p=getattr(raw, "dual_power_balance_p", None),
        dual_power_balance_q=getattr(raw, "dual_power_balance_q", None),
        dual_voltage_drop=getattr(raw, "dual_voltage_drop", None),
        dual_voltage_limits_lower=getattr(raw, "dual_voltage_limits_lower", None),
        dual_voltage_limits_upper=getattr(raw, "dual_voltage_limits_upper", None),
        objective_value=getattr(raw, "objective_value", None),
        converged=True,
        solver=solver,
        solve_time=getattr(raw, "solve_time", None),
        result_type="opf",
        raw_result=raw,
        model=model,
        case=case,
        log=getattr(raw, "log", ""),
    )


def device_frame(raw: Any, variable: str) -> Optional[pd.DataFrame]:
    """The result frame of a device variable, or None if the model has no such device."""
    frame = getattr(raw, variable, None)
    return None if frame is None or frame.empty else frame


def _phase_columns(frame: pd.DataFrame) -> list[str]:
    return [phase for phase in PHASES if phase in frame.columns]


def on_phases(
    frame: pd.DataFrame, phases_by_device: dict[str, list[str]], split: bool
) -> pd.DataFrame:
    """Device ``value`` column -> one column per phase of the device.

    ``split`` divides the value by the number of phases (powers); otherwise the
    value is copied onto each phase (states).
    """
    out = frame[DEVICE_KEYS].copy()
    n_phases = frame["device_name"].map(lambda device: len(phases_by_device[device]))
    value = frame["value"] / n_phases if split else frame["value"]
    for phase in PHASES:
        on_phase = frame["device_name"].map(lambda d: phase in phases_by_device[d])
        if on_phase.any():
            out[phase] = value.where(on_phase)
    return out


def split_over_phases(
    frame: pd.DataFrame, phases_by_device: dict[str, list[str]]
) -> pd.DataFrame:
    """Device totals -> total / n on each phase of the device."""
    return on_phases(frame, phases_by_device, split=True)


def sum_per_bus(frame: pd.DataFrame) -> pd.DataFrame:
    """Sum device rows per bus and time step (phase or ``value`` columns)."""
    columns = _phase_columns(frame) or ["value"]
    return frame.groupby(BUS_KEYS, as_index=False)[columns].sum(min_count=1)


def weighted_mean_per_bus(frame: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """Average device rows per bus and time step, weighted per row and column."""
    columns = list(weights.columns)
    weights = weights.where(frame[columns].notna())
    groups = [frame[key] for key in BUS_KEYS]
    numerator = (frame[columns] * weights).groupby(groups).sum()
    denominator = weights.groupby(groups).sum()
    return (numerator / denominator).reset_index()


def capacitor_states(raw: Any, variable: str) -> Optional[pd.DataFrame]:
    """``u_cap`` or ``z_cap`` per bus-phase, weighted by each phase's rating q / n."""
    frame = device_frame(raw, variable)
    if frame is None:
        return None
    model = raw.model
    phases_by_device = model.cap_phases_by_device
    if "value" in frame.columns:  # u_cap: one state per device
        frame = on_phases(frame, phases_by_device, split=False)
    phase_rating = {
        device: abs(pyo.value(model.cap_q_nom[device])) / len(phases)
        for device, phases in phases_by_device.items()
    }
    rating = frame["device_name"].map(phase_rating)
    weights = pd.DataFrame({phase: rating for phase in _phase_columns(frame)})
    return weighted_mean_per_bus(frame, weights)


def state_of_charge(raw: Any) -> Optional[pd.DataFrame]:
    """Bus SOC, weighted by energy capacity so that SOC times capacity adds up."""
    frame = device_frame(raw, "soc")
    if frame is None:
        return None
    capacity = {
        device: pyo.value(raw.model.energy_capacity[device])
        for device in raw.model.bat_set
    }
    weights = pd.DataFrame({"value": frame["device_name"].map(capacity).abs()})
    return weighted_mean_per_bus(frame, weights)


def currents_from_l_flow(l_flow: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Branch current magnitudes ``sqrt(L)`` from the squared-current variable.

    Returns None when there is no ``l_flow`` (e.g. LinDistFlow).
    """
    if l_flow is None:
        return None
    id_cols = [
        col for col in ("fb", "tb", "from_name", "to_name", "t") if col in l_flow
    ]
    currents = l_flow[id_cols].copy()
    for pair, phase in _DIAGONAL_PAIRS.items():
        if pair in l_flow:
            currents[phase] = np.sqrt(l_flow[pair].clip(lower=0.0))
    return currents


def tap_ratios(
    reg_taps: Optional[pd.DataFrame], reg_data: pd.DataFrame
) -> Optional[pd.DataFrame]:
    """Regulator ratio ``1 + step * tap`` per device and time step.

    ``step = (ratio_max - ratio_min) / num_taps`` of the device. Returns the
    ``reg_taps`` columns plus ``ratio``, or None without controlled taps.
    """
    if reg_taps is None:
        return None
    steps = {row["device_name"]: reg_tap_step(row) for _, row in reg_data.iterrows()}
    ratios = reg_taps.copy()
    ratios["ratio"] = 1 + ratios["device_name"].map(steps) * ratios["tap"]
    return ratios
