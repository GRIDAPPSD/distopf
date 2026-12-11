"""Per-unit to physical units (kV, kW, kVAr) for the dashboard's result tabs.

The plotting code works in per-unit. To show physical units the dashboard
scales a copy of the result tables, then relabels the "(p.u.)" axis titles of
the figures drawn from them.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Optional

import pandas as pd
import plotly.graph_objects as go

from distopf.report import case_s_base
from distopf.results import PHASE_COLUMNS, PowerFlowResult

PER_UNIT = "pu"
PHYSICAL = "physical"
UNIT_OPTIONS = [
    {"label": "p.u.", "value": PER_UNIT},
    {"label": "kV · kW · kVAr", "value": PHYSICAL},
]

_POWER_TABLES = (
    "active_power_flows",
    "reactive_power_flows",
    "active_power_generation",
    "reactive_power_generation",
    "active_power_loads",
    "reactive_power_loads",
    "battery_active_power",
    "battery_reactive_power",
    "capacitor_reactive_power",
)
_PU_LABEL = re.compile(r"\((?:p\.u\.|pu)\)")  # "(p.u.)" or "(pu)"


def can_show_physical(result: Optional[PowerFlowResult]) -> bool:
    """Physical units need the case's single ``s_base`` and per-bus voltage bases."""
    if result is None or result.case is None:
        return False
    return case_s_base(result.case) is not None and (
        "v_ln_base" in result.case.bus_data.columns
    )


def _scale_phases(table: Optional[pd.DataFrame], factor) -> Optional[pd.DataFrame]:
    """Copy of ``table`` with its phase columns multiplied by ``factor``."""
    if table is None:
        return None
    table = table.copy()
    phases = [c for c in PHASE_COLUMNS if c in table.columns]
    table[phases] = table[phases].mul(factor, axis=0)
    return table


def to_physical_units(result: PowerFlowResult) -> PowerFlowResult:
    """Copy of ``result`` with voltages in kV (line to neutral) and power in kW/kVAr.

    Raises ``ValueError`` when the case has no single ``s_base`` (see
    ``can_show_physical``).
    """
    if not can_show_physical(result):
        raise ValueError("Physical units need a case with one s_base and v_ln_base.")
    s_base_kva = case_s_base(result.case) / 1e3
    kv_by_bus = result.case.bus_data.set_index("id")["v_ln_base"] / 1e3
    changes = {
        name: _scale_phases(getattr(result, name), s_base_kva) for name in _POWER_TABLES
    }
    voltages = result.voltages
    if voltages is not None:
        changes["voltages"] = _scale_phases(voltages, voltages["id"].map(kv_by_bus))
    return replace(result, **changes)


def _unit_for(text: str) -> str:
    """Physical unit for a quantity named in an axis or subplot title."""
    if re.search(r"voltage|\bΔ?V\b", text, re.IGNORECASE):
        return "kV"
    if re.search(r"reactive|\bQ\b", text, re.IGNORECASE):
        return "kVAr"
    if re.search(r"apparent|\bS\b", text):
        return "kVA"
    return "kW"


def _relabel(text: str) -> str:
    if not _PU_LABEL.search(text):
        return text
    if text.strip() == "Power (p.u.)":  # system totals mix P and Q
        return "Power (kW, kVAr)"
    return _PU_LABEL.sub(f"({_unit_for(text)})", text)


def relabel_units(fig: go.Figure) -> go.Figure:
    """Replace "(p.u.)" in axis titles, subplot titles and legend names with kV,
    kW or kVAr, judging from the quantity's name."""
    for axis in [*fig.select_xaxes(), *fig.select_yaxes()]:
        if axis.title.text:
            axis.title.text = _relabel(axis.title.text)
    for annotation in fig.layout.annotations:
        if annotation.text:
            annotation.text = _relabel(annotation.text)
    if fig.layout.title.text:
        fig.layout.title.text = _relabel(fig.layout.title.text)
    for trace in fig.data:
        if trace.name:
            trace.name = _relabel(trace.name)
    return fig
