"""Extract OpenDSS Generator elements into the GAD `gen_data` table (schema v1)."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from distopf.dss_importer.gad_devices.injector import (
    bus_and_phases,
    injector_table,
    read_property,
    register_shape,
    to_per_unit,
)
from distopf.gad_models.common.schema import GEN_COLUMNS, empty_device_table

if TYPE_CHECKING:
    from distopf.dss_importer.gad_dss_to_csv_converter import GadDSSToCSVConverter

# Contract columns of `gen_data` (defined once in gad_models.common.schema).
COLUMNS = GEN_COLUMNS

_VOLTAGE_REGULATING_MODEL = 3


def extract_generator(conv: GadDSSToCSVConverter) -> pd.DataFrame:
    """One row per OpenDSS Generator, with exactly the `gen_data` contract columns.

    ``p``, ``q`` and ``s_max`` are totals (per unit). ``q_min``/``q_max`` are
    OpenDSS's Minkvar/Maxkvar (default: -/+ 2 * kvar).

    A Model=3 (voltage-regulating) generator becomes a Q-controlled device:
    P stays at kW and the OPF chooses Q within Minkvar..Maxkvar. Its ``q`` is
    the Q OpenDSS solved for in the current solution (not the ``kvar``
    property), so the converted case reproduces the solved circuit, and
    ``v_set`` keeps its voltage setpoint. One warning lists these generators.
    """
    rows = []
    voltage_regulating = []
    dss = conv.dss
    flag = dss.Generators.First()
    while flag:
        element = f"Generator.{dss.Generators.Name()}"
        device_name = element.lower()
        bus_name, phases = bus_and_phases(conv, device_name)
        p = to_per_unit(conv, dss.Generators.kW())
        q = to_per_unit(conv, dss.Generators.kvar())
        control_variable = ""
        v_set = np.nan
        if dss.Generators.Model() == _VOLTAGE_REGULATING_MODEL:
            voltage_regulating.append(device_name)
            control_variable = "Q"
            q = to_per_unit(conv, _solved_kvar(conv))
            v_set = (
                float(read_property(conv, element, "Vpu"))
                * _rated_ln_volts(conv, phases)
                / conv._nominal_voltage_bases[bus_name]
            )
        rows.append(
            dict(
                device_name=device_name,
                type="generator",
                bus_name=bus_name,
                phases=phases,
                p=p,
                s_max=to_per_unit(conv, dss.Generators.kVARated()),
                p_min=0.0,
                p_max=p,
                q=q,
                q_min=to_per_unit(conv, float(read_property(conv, element, "Minkvar"))),
                q_max=to_per_unit(conv, float(read_property(conv, element, "Maxkvar"))),
                control_variable=control_variable,
                v_set=v_set,
                gen_shape=register_shape(conv, element),
                cost=0.0,
            )
        )
        flag = dss.Generators.Next()
    if voltage_regulating:
        warnings.warn(
            f"{voltage_regulating}: Model=3 (voltage-regulating) generators are "
            "converted as Q-controlled devices; q is the solved OpenDSS Q and the "
            "voltage setpoint is kept in v_set but not enforced.",
            stacklevel=2,
        )
    return injector_table(rows, COLUMNS, empty_device_table("gen_data"))


def _solved_kvar(conv: GadDSSToCSVConverter) -> float:
    """Reactive power (kvar) the active generator injects in the current solution.

    ``CktElement.Powers`` is (P, Q) per conductor flowing into the element, so
    the injection is minus the sum of the Q entries.
    """
    return -float(sum(conv.dss.CktElement.Powers()[1::2]))


def _rated_ln_volts(conv: GadDSSToCSVConverter, phases: str) -> float:
    """Line-to-neutral volts of the active generator's rated kV.

    OpenDSS gives kV line-to-line for multi-phase elements and across the
    terminals for single-phase ones.
    """
    volts = conv.dss.Generators.kV() * 1000
    if conv.dss.CktElement.NumPhases() > 1:
        return volts / np.sqrt(3)
    if phases == "s1s2":  # 240 V across both secondary legs
        return volts / 2
    if phases in ("a", "b", "c", "s1", "s2"):  # one phase to neutral
        return volts
    return volts / np.sqrt(3)  # 1-element delta across two primary phases
