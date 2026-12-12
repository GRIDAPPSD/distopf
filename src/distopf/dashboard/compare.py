"""Kept runs and their labels for the dashboard's run comparison.

The comparison itself (table, overlaid tabs, differences from a baseline)
lives in ``distopf.report`` and ``distopf.utils.results_comparison`` so the
static report can use it too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


from distopf.api import Case
from distopf.results import PowerFlowResult

MAX_RUNS = 5  # runs kept at once; the oldest other run is dropped beyond this
MAX_LEGEND_NAME = 24  # longer run labels show as ``Run N`` in plot legends


@dataclass
class Run:
    """One finished run: what the dashboard needs to show it again."""

    run_id: int  # stable id for the chip's buttons; shown as ``run_id + 1``
    label: str
    result: PowerFlowResult  # the result shown for this run (OPF or exact power flow)
    opf_result: Optional[PowerFlowResult]
    exact_results: dict[str, PowerFlowResult] = field(default_factory=dict)
    view: str = "opf"
    run_info: dict[str, str] = field(default_factory=dict)
    run_label: str = ""


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def case_label(
    case: Case, modifications: dict[str, Optional[float]], disable: list[str]
) -> str:
    """Case name plus any modifications, e.g. ``ieee13 · load_mult=1.2 · no bat``."""
    parts = [case.name or "case"]
    parts += [f"{k}={v:g}" for k, v in modifications.items() if v is not None]
    if disable:
        parts.append("no " + ", ".join(disable))
    return " · ".join(parts)


def unique_label(label: str, taken: list[str]) -> str:
    """``label``, or ``label (2)``, ``label (3)``... if already used."""
    candidate, n = label, 2
    while candidate in taken:
        candidate, n = f"{label} ({n})", n + 1
    return candidate
