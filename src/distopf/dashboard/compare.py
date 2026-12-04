"""Comparing the current result with up to three pinned runs.

Pure helpers: run labels, network compatibility, the comparison table (with
differences from the current run), and comparison versions of the dashboard's
result tabs. The dashboard decides when to call them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from distopf.api import Case
from distopf.dashboard.figures import RUN_COLORS
from distopf.plot import plot_line_flow_vs_distance, plot_voltage_vs_distance
from distopf.report import case_s_base, report_tabs, summary_rows, totals_table
from distopf.results import PowerFlowResult

MAX_PINNED = 3
CURRENT_LABEL = "Current"
_PHASES = ["a", "b", "c", "s1", "s2"]


@dataclass
class PinnedRun:
    pin_id: int  # stable id for the remove button
    label: str
    result: PowerFlowResult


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


def run_label(
    analysis: str,
    objective: str,
    control_variable: str,
    formulation: str,
    wrapper: str,
    solver: Optional[str],
    pf_solver: str,
) -> str:
    """Short description of a run configuration."""
    if analysis == "pf":
        return f"{pf_solver.upper()} power flow"
    method = f"{formulation}/{wrapper}" + (f"/{solver}" if solver else "")
    return f"{method} · {objective} · control {control_variable or 'none'}"


def unique_label(label: str, taken: list[str]) -> str:
    """``label``, or ``label (2)``, ``label (3)``... if already used."""
    candidate, n = label, 2
    while candidate in taken:
        candidate, n = f"{label} ({n})", n + 1
    return candidate


# ---------------------------------------------------------------------------
# Compatibility
# ---------------------------------------------------------------------------


def same_network(a: Optional[Case], b: Optional[Case]) -> bool:
    """True when two cases share bus and branch topology, so profiles align."""
    if a is None or b is None:
        return False
    if len(a.bus_data) != len(b.bus_data) or len(a.branch_data) != len(b.branch_data):
        return False
    return (
        a.bus_data.id.tolist() == b.bus_data.id.tolist()
        and a.branch_data.fb.tolist() == b.branch_data.fb.tolist()
        and a.branch_data.tb.tolist() == b.branch_data.tb.tolist()
    )


def split_by_network(
    case: Case, runs: dict[str, PowerFlowResult]
) -> tuple[dict[str, PowerFlowResult], list[str]]:
    """``(runs on case's network, labels of the others)``. Current always stays."""
    comparable = {
        label: result
        for label, result in runs.items()
        if label == CURRENT_LABEL or same_network(result.case, case)
    }
    return comparable, [label for label in runs if label not in comparable]


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------


def _metrics(result: PowerFlowResult) -> dict[str, str]:
    """Run summary plus mean system totals (with units) for one result."""
    metrics = {label: value for label, value in summary_rows(result) if label != "Case"}
    totals = totals_table(result)
    if totals is not None:
        column = totals.header.index("Mean" if "Mean" in totals.header else "Value")
        for label, unit, *values in totals.rows:
            metrics[f"{label} ({unit})"] = values[column - 2]
    return metrics


def voltage_difference(
    a: PowerFlowResult, b: PowerFlowResult
) -> Optional[tuple[float, float]]:
    """``(max, mean)`` of ``|V_b - V_a|`` (p.u.) over matching buses, phases and
    time steps, or None when the results share no voltages."""
    if a.voltages is None or b.voltages is None:
        return None
    keys = ["id", "t"]
    left = a.voltages if "t" in a.voltages else a.voltages.assign(t=0)
    right = b.voltages if "t" in b.voltages else b.voltages.assign(t=0)
    phases = [ph for ph in _PHASES if ph in left and ph in right]
    if not phases:
        return None
    merged = left[keys + phases].merge(
        right[keys + phases], on=keys, suffixes=("_a", "_b")
    )
    diff = np.abs(
        merged[[f"{ph}_b" for ph in phases]].to_numpy(dtype=float)
        - merged[[f"{ph}_a" for ph in phases]].to_numpy(dtype=float)
    )
    if diff.size == 0 or np.isnan(diff).all():
        return None
    return float(np.nanmax(diff)), float(np.nanmean(diff))


def _mean_slack(result: PowerFlowResult) -> dict[str, float]:
    totals = result.system_totals()
    return {c: float(totals[c].mean()) for c in ("slack_p", "slack_q") if c in totals}


def _difference_rows(
    runs: dict[str, PowerFlowResult], baseline: str
) -> list[list[str]]:
    """Rows comparing every run with ``runs[baseline]`` ("–" for the baseline)."""
    base = runs[baseline]
    s_base = case_s_base(base.case)
    scale = s_base / 1e3 if s_base is not None else 1.0
    units = (
        {"p": "kW", "q": "kvar"} if s_base is not None else {"p": "p.u.", "q": "p.u."}
    )
    base_slack = _mean_slack(base)

    max_dv, mean_dv = "Max |ΔV| vs baseline (p.u.)", "Mean |ΔV| vs baseline (p.u.)"
    rows: dict[str, list[str]] = {max_dv: [], mean_dv: []}
    for part in ("p", "q"):
        rows[f"Slack {part.upper()} Δ vs baseline ({units[part]})"] = []
        rows[f"Slack {part.upper()} Δ vs baseline (%)"] = []

    for label, result in runs.items():
        if label == baseline:
            for values in rows.values():
                values.append("–")
            continue
        dv = None
        if same_network(result.case, base.case):
            dv = voltage_difference(base, result)
        rows[max_dv].append(f"{dv[0]:.5f}" if dv else "–")
        rows[mean_dv].append(f"{dv[1]:.5f}" if dv else "–")
        slack = _mean_slack(result)
        for part in ("p", "q"):
            column = f"slack_{part}"
            absolute = rows[f"Slack {part.upper()} Δ vs baseline ({units[part]})"]
            percent = rows[f"Slack {part.upper()} Δ vs baseline (%)"]
            if column not in slack or column not in base_slack:
                absolute.append("–")
                percent.append("–")
                continue
            delta = slack[column] - base_slack[column]
            reference = abs(base_slack[column])
            absolute.append(f"{delta * scale:+,.2f}")
            percent.append(f"{100 * delta / reference:+.2f}%" if reference > 0 else "–")
    return [[name, *values] for name, values in rows.items()]


def comparison_table(
    runs: dict[str, PowerFlowResult], baseline: str = CURRENT_LABEL
) -> tuple[list[str], list[list[str]]]:
    """``(header, rows)``: one column per run, one row per metric, then the
    differences from ``runs[baseline]``. Totals are means over time steps."""
    per_run = {label: _metrics(result) for label, result in runs.items()}
    metric_names: list[str] = []
    for metrics in per_run.values():
        metric_names += [m for m in metrics if m not in metric_names]
    rows = [
        [name, *[per_run[label].get(name, "–") for label in runs]]
        for name in metric_names
    ]
    header = [f"{label} (baseline)" if label == baseline else label for label in runs]
    return ["Metric", *header], rows + _difference_rows(runs, baseline)


# ---------------------------------------------------------------------------
# Comparison versions of the result tabs
# ---------------------------------------------------------------------------


def system_timeseries_comparison(runs: dict[str, PowerFlowResult]) -> go.Figure:
    """Voltage envelope and slack bus power over time, one line per run."""
    titles = [
        "Max voltage (p.u.)",
        "Min voltage (p.u.)",
        "Slack bus P (p.u.)",
        "Slack bus Q (p.u.)",
    ]
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, subplot_titles=titles, vertical_spacing=0.06
    )
    for i, (label, result) in enumerate(runs.items()):
        series: list[Optional[pd.Series]] = [None, None, None, None]
        v = result.voltages
        if v is not None and len(v) > 0:
            v = v if "t" in v else v.assign(t=0)
            by_t = v.groupby("t")[[ph for ph in _PHASES if ph in v]]
            series[0] = by_t.max().max(axis=1)
            series[1] = by_t.min().min(axis=1)
        totals = result.system_totals()
        for index, column in ((2, "slack_p"), (3, "slack_q")):
            if column in totals:
                series[index] = totals[column]
        for row, values in enumerate(series, start=1):
            if values is None:
                continue
            fig.add_trace(
                go.Scatter(
                    x=values.index,
                    y=values.to_numpy(),
                    mode="lines+markers",
                    name=label,
                    legendgroup=label,
                    showlegend=row == 1,
                    line=dict(color=RUN_COLORS[i % len(RUN_COLORS)]),
                ),
                row=row,
                col=1,
            )
    fig.update_xaxes(title_text="Time step", row=4, col=1)
    fig.update_layout(height=900, title="System over time — runs compared")
    return fig


def _per_run_figures(tab: str, runs: dict[str, PowerFlowResult]) -> list[go.Figure]:
    """Each run's own figures for ``tab``, titled with the run label."""
    figures = []
    for label, result in runs.items():
        build = report_tabs(result).get(tab)
        if build is None:
            continue
        for fig in build():
            fig.update_layout(title=f"{label}: {fig.layout.title.text or tab}")
            figures.append(fig)
    return figures


def comparison_tab_figures(
    tab: str,
    case: Case,
    runs: dict[str, PowerFlowResult],
    t: Optional[int],
    baseline: str = CURRENT_LABEL,
) -> list[go.Figure]:
    """Figures for result tab ``tab`` comparing ``runs`` (Current first).

    Profiles overlay only the runs on ``case``'s network and are drawn at time
    step ``t``; voltage differences are taken from ``baseline``. The
    per-branch flow chart and the schedules show Current only; tabs without an
    overlay version show each run's figures in turn.
    """
    current = runs[CURRENT_LABEL]
    comparable, _ = split_by_network(case, runs)
    if tab == "Timeseries":
        return [system_timeseries_comparison(runs)]
    if tab == "Voltages":
        figures = [
            plot_voltage_vs_distance(case, comparable, title="Voltage vs distance", t=t)
        ]
        if baseline in comparable:
            figures.append(
                plot_voltage_vs_distance(
                    case,
                    comparable,
                    title=f"Voltage difference from {baseline}",
                    t=t,
                    reference=baseline,
                )
            )
        return figures
    if tab == "Power Flows":
        figures = [
            plot_line_flow_vs_distance(
                case,
                comparable,
                title=f"{power_type.capitalize()} line flow vs distance",
                t=t,
                power_type=power_type,
            )
            for power_type in ("active", "reactive")
        ]
        branch_flows = current.plot_power_flows()
        branch_flows.update_layout(title=f"{CURRENT_LABEL}: power flow by branch")
        return [*figures, branch_flows]
    if tab == "Schedules":
        return report_tabs(current)[tab]()
    return _per_run_figures(tab, runs)
