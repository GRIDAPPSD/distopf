"""Static, self-contained HTML report for a PowerFlowResult.

The report is a single HTML file with a summary header and one tab per plot
group. It needs no server, so it can be shared or archived next to
``PowerFlowResult.save()`` output.
"""

from __future__ import annotations

import html
import re
import webbrowser
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from distopf.plot import (
    plot_line_flow_vs_distance,
    plot_system_timeseries,
    plot_voltage_vs_distance,
)
from distopf.results import PHASE_COLUMNS, PowerFlowResult
from distopf.solver_support import solver_name
from distopf.utils.results_comparison import compare_runs, split_by_network


def _has_rows(df: pd.DataFrame | None) -> bool:
    return df is not None and len(df) > 0


def _is_multi_step(df: pd.DataFrame | None) -> bool:
    return df is not None and "t" in df.columns and df["t"].nunique() > 1


def _network_figures(result: PowerFlowResult) -> list[go.Figure]:
    network = result.plot_network()
    network.update_layout(height=800)
    return [network]


def _flow_profile_figures(result: PowerFlowResult, t: int | None) -> list[go.Figure]:
    return [
        result.plot_line_flow_vs_distance(
            power_type=power_type,
            title=f"{power_type.capitalize()} Line Flow vs Distance from Source",
            t=t,
        )
        for power_type in ("active", "reactive")
    ]


def report_tabs(
    result: PowerFlowResult, t: int | None = None
) -> dict[str, Callable[[], list[go.Figure]]]:
    """Return ``{tab title: build}`` for every plot group the result has data for.

    Each ``build()`` returns that tab's figures. Building is deferred so callers
    such as the Dash dashboard only pay for the tab being shown.

    ``t`` fixes the time step of the voltage, power flow and generator plots.
    With None, multi-step results get a plotly slider that animates the steps.
    """
    case = result.case
    has_voltages = _has_rows(result.voltages)
    has_flows = _has_rows(result.active_power_flows) and _has_rows(
        result.reactive_power_flows
    )
    tabs: dict[str, Callable[[], list[go.Figure]]] = {}

    if case is not None and has_voltages:
        tabs["Network"] = lambda: _network_figures(result)
    if _is_multi_step(result.voltages):
        tabs["Timeseries"] = lambda: [result.plot_system_timeseries()]
    if has_voltages and case is not None:
        tabs["Voltages"] = lambda: [result.plot_voltage_vs_distance(t=t)]
    elif has_voltages:  # without a case there is no topology to measure distance
        tabs["Voltages"] = lambda: [result.plot_voltages(t=t)]
    if has_flows and case is not None:
        tabs["Power Flows"] = lambda: [
            *_flow_profile_figures(result, t),
            result.plot_power_flows(t=t),
        ]
    elif has_flows:
        tabs["Power Flows"] = lambda: [result.plot_power_flows(t=t)]
    if _has_rows(result.active_power_generation) and _has_rows(
        result.reactive_power_generation
    ):
        tabs["Generators"] = lambda: [result.plot_gens(t=t)]
    if _has_rows(result.battery_active_power) and _has_rows(result.soc):
        tabs["Batteries"] = lambda: [result.plot_batteries()]
    if _has_rows(result.reg_taps):
        tabs["Regulators"] = lambda: [result.plot_regulator_taps()]
    if case is not None and _has_rows(case.schedules):
        tabs["Schedules"] = lambda: [case.plot_schedules()]
    return tabs


def build_report_figures(result: PowerFlowResult) -> dict[str, list[go.Figure]]:
    """Return ``{tab title: figures}`` for every plot the result has data for."""
    return {name: build() for name, build in report_tabs(result).items()}


def _voltage_range(v: pd.DataFrame | None) -> str:
    """Lowest and highest voltage magnitude in p.u. (kV would mix voltage levels)."""
    if v is None or len(v) == 0:
        return "n/a"
    values = v[[c for c in PHASE_COLUMNS if c in v.columns]].astype(float)
    return f"{values.min().min():.4f} – {values.max().max():.4f}"


def _case_label(result: PowerFlowResult) -> str | None:
    """``result.case_name``, else the case's name."""
    if result.case_name:
        return result.case_name
    return result.case.name if result.case is not None else None


def clock_label(step: int, delta_t: float) -> str:
    """``HH:MM`` for a time step (hours may pass 24 on long runs)."""
    minutes = round(step * delta_t * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def time_horizon(case) -> str:
    """Clock times and resolution of a case's window, e.g. ``00:00 – 23:00, 1 h``."""
    last_step = case.start_step + case.n_steps - 1
    first = clock_label(case.start_step, case.delta_t)
    last = clock_label(last_step, case.delta_t)
    span = first if case.n_steps == 1 else f"{first} – {last}"
    if case.delta_t < 1:
        resolution = f"{round(case.delta_t * 60)} min"
    else:
        resolution = f"{case.delta_t:g} h"
    return f"{span}, {resolution}"


def _step_range(v: pd.DataFrame | None) -> str:
    """First and last time step of a result table, e.g. ``12 to 15``."""
    if v is None or "t" not in v.columns or len(v) == 0:
        return "0"
    first, last = int(v["t"].min()), int(v["t"].max())
    return str(first) if first == last else f"{first} to {last}"


def status_word(result: PowerFlowResult) -> str:
    """ "converged" / "diverged" (power flow), "optimal" / the solver's
    termination condition, e.g. "infeasible" (OPF)."""
    is_opf = result.result_type == "opf"
    if result.converged:
        return "optimal" if is_opf else "converged"
    if is_opf:
        return str(result.termination_condition or result.solver_status)
    return "diverged"


def _iterations(result: PowerFlowResult) -> int | None:
    """Solver iterations: the stored count, else the one IPOPT prints in its log."""
    if result.iterations is not None:
        return result.iterations
    match = re.search(r"Number of Iterations\.*:\s*(\d+)", result.log)
    return int(match.group(1)) if match else None


def solver_rows(
    result: PowerFlowResult,
    backend: str | None = None,
    formulation: str | None = None,
    objective_name: str | None = None,
) -> list[tuple[str, str]]:
    """Label/value pairs about the solve: solver, status, objective, time, ...

    Status is "converged" or "diverged" for power flows and "optimal" (or the
    termination condition, e.g. "infeasible") for OPF runs. ``backend``,
    ``formulation`` and ``objective_name`` (e.g. "min losses") are shown when
    given; the backend falls back to the one stored on the result.
    """
    rows = [("Solver", solver_name(result.solver))]
    if backend or result.backend:
        rows.append(("Backend", backend or str(result.backend)))
    if formulation:
        rows.append(("Formulation", formulation))
    rows.append(("Status", status_word(result)))
    if result.objective_value is not None:
        label = f"Objective ({objective_name})" if objective_name else "Objective"
        rows.append((label, f"{result.objective_value:.6g}"))
    if result.solve_time is not None:
        rows.append(("Solve time", f"{result.solve_time:.3f} s"))
    iterations = _iterations(result)
    if iterations is not None:
        rows.append(("Iterations", str(iterations)))
    return rows


def _power_units(case, per_unit: bool) -> tuple[float, dict[str, str]]:
    """``(scale from p.u., unit names)``: kW/kvar/kVA/kWh with one ``s_base``."""
    s_base = None if per_unit else case_s_base(case)
    if s_base is None:
        return 1.0, {"p": "p.u.", "q": "p.u.", "s": "p.u.", "e": "p.u.·h"}
    return s_base / 1e3, {"p": "kW", "q": "kvar", "s": "kVA", "e": "kWh"}


def _clean(value: float, decimals: int) -> float:
    """Round and turn -0.0 into 0.0, so noise does not print as ``-0.00``."""
    return round(float(value), decimals) + 0.0


def _loss_and_peak_rows(
    result: PowerFlowResult, per_unit: bool
) -> list[tuple[str, str]]:
    """Total energy losses, their share of the load energy, and the substation peak."""
    case = result.case
    if case is None:
        return []
    totals = result.system_totals()
    scale, units = _power_units(case, per_unit)
    rows: list[tuple[str, str]] = []
    if "loss_p" in totals and "load_p" in totals:
        load_energy = totals["load_p"].sum()
        loss_energy = totals["loss_p"].sum()
        text = f"{_clean(loss_energy * case.delta_t * scale, 1):,.1f} {units['e']}"
        if load_energy:
            percent = _clean(100 * loss_energy / load_energy, 2)
            text += f" ({percent:.2f} % of load energy)"
        rows.append(("Total losses", text))
    if "slack_p" in totals:
        peak_step = totals["slack_p"].idxmax()
        peak = f"{totals['slack_p'].max() * scale:,.1f} {units['p']}"
        rows.append(
            (
                "Peak substation demand",
                f"{peak} at {clock_label(peak_step, case.delta_t)}",
            )
        )
    return rows


def _soc_row(result: PowerFlowResult) -> list[tuple[str, str]]:
    """Mean battery state of charge at the first and last step."""
    soc = result.soc
    if soc is None or len(soc) == 0:
        return []
    by_step = soc.groupby("t")["value"].mean() * 100
    return [
        (
            "Battery SOC (start → end)",
            f"{by_step.iloc[0]:.0f} % → {by_step.iloc[-1]:.0f} %",
        )
    ]


def run_rows(result: PowerFlowResult, per_unit: bool = False) -> list[tuple[str, str]]:
    """Label/value pairs describing what the run covers and produced: time
    horizon, voltage range (always p.u.), energy losses, substation peak and
    battery state of charge. Powers are in kW/kvar unless ``per_unit``."""
    if result.case is not None:
        horizon = ("Time horizon", time_horizon(result.case))
    else:
        horizon = ("Step range", _step_range(result.voltages))
    return [
        horizon,
        ("Voltage range (p.u.)", _voltage_range(result.voltages)),
        *_loss_and_peak_rows(result, per_unit),
        *_soc_row(result),
    ]


def voltage_violations(result: PowerFlowResult) -> int | None:
    """Number of bus-phase-time voltages outside the case's ``v_min``/``v_max``.

    None without a case or voltages. The voltage table holds magnitudes, so the
    values compare directly with the limits.
    """
    v, case = result.voltages, result.case
    if v is None or case is None or not {"v_min", "v_max"} <= set(case.bus_data):
        return None
    limits = case.bus_data.set_index("id")
    phases = [c for c in PHASE_COLUMNS if c in v.columns]
    values = v[phases].astype(float).to_numpy()
    low = v["id"].map(limits["v_min"]).to_numpy(dtype=float)[:, None]
    high = v["id"].map(limits["v_max"]).to_numpy(dtype=float)[:, None]
    tolerance = 1e-6
    return int(np.sum((values < low - tolerance) | (values > high + tolerance)))


def loss_percent(result: PowerFlowResult) -> float | None:
    """Real power losses as a percentage of load energy, None without the data."""
    totals = result.system_totals()
    if "loss_p" in totals and "load_p" in totals and totals["load_p"].sum():
        return _clean(100 * totals["loss_p"].sum() / totals["load_p"].sum(), 2)
    return None


def key_results(result: PowerFlowResult) -> list[tuple[str, str]]:
    """Headline numbers as ``(label, value)``; unavailable ones are left out."""
    cards = [("Status", status_word(result))]
    if result.objective_value is not None:
        cards.append(("Objective", f"{result.objective_value:.6g}"))
    if result.voltages is not None and len(result.voltages):
        cards.append(("Voltage range (p.u.)", _voltage_range(result.voltages)))
    percent = loss_percent(result)
    if percent is not None:
        cards.append(("Losses (% of load energy)", f"{percent:.2f} %"))
    violations = voltage_violations(result)
    if violations is not None:
        cards.append(("Voltage violations", str(violations)))
    return cards


def summary_rows(result: PowerFlowResult) -> list[tuple[str, str]]:
    """Case name, ``solver_rows`` and ``run_rows`` in one list."""
    return [
        ("Case", _case_label(result) or "n/a"),
        *solver_rows(result),
        *run_rows(result),
    ]


def case_one_line(case) -> str:
    """One-line case description, e.g.
    ``ieee123 · 130 buses · 129 branches (118 line, 6 switch, 5 xfmr) · 5 reg``."""
    kinds = {"transformer": "xfmr"}
    branch_types = case.branch_data["type"].value_counts()
    detail = ", ".join(
        f"{n} {kinds.get(kind, kind)}" for kind, n in branch_types.items()
    )
    parts = [
        case.name or "case",
        f"{len(case.bus_data)} buses",
        f"{len(case.branch_data)} branches" + (f" ({detail})" if detail else ""),
    ]
    for count, label in (
        (len(case.reg_data), "reg"),
        (len(case.cap_data), "cap"),
        (len(case.gen_data), "gen"),
        (len(case.bat_data), "batt"),
    ):
        if count:
            parts.append(f"{count} {label}")
    return " · ".join(parts)


def case_summary_rows(case, per_unit: bool = False) -> list[tuple[str, str]]:
    """Label/value pairs describing a case before it is solved: device counts
    and nominal totals (kW/kvar/kVA/kWh when the case has one ``s_base``,
    otherwise p.u.; ``per_unit=True`` forces p.u.).

    Loads are the case's nominal values, before schedules and multipliers.
    """
    scale, units = _power_units(case, per_unit)

    def total(df, columns: list[str]) -> float:
        present = [c for c in columns if c in df.columns]
        return float(df[present].astype(float).sum().sum() * scale)

    branch_types = case.branch_data["type"].value_counts()
    branches = ", ".join(f"{n} {kind}" for kind, n in branch_types.items())
    rows = [
        ("Case", case.name or "n/a"),
        ("Buses", str(len(case.bus_data))),
        ("Branches", f"{len(case.branch_data)} ({branches})" if branches else "0"),
        ("Regulators", str(len(case.reg_data))),
        ("Capacitors", str(len(case.cap_data))),
        ("Generators", str(len(case.gen_data))),
        ("Batteries", str(len(case.bat_data))),
        (
            f"Nominal load P ({units['p']})",
            f"{total(case.bus_data, ['pl_a', 'pl_b', 'pl_c']):,.1f}",
        ),
        (
            f"Nominal load Q ({units['q']})",
            f"{total(case.bus_data, ['ql_a', 'ql_b', 'ql_c']):,.1f}",
        ),
    ]
    if len(case.gen_data):
        rating = total(case.gen_data, ["s_a_max", "s_b_max", "s_c_max"])
        rows.append((f"Generator rating ({units['s']})", f"{rating:,.1f}"))
    if len(case.cap_data):
        capacitors = total(case.cap_data, ["q_a", "q_b", "q_c"])
        rows.append((f"Capacitor Q ({units['q']})", f"{capacitors:,.1f}"))
    if len(case.bat_data):
        power = float(case.bat_data["s_max"].astype(float).sum() * scale)
        energy = float(case.bat_data["energy_capacity"].astype(float).sum() * scale)
        rows.append((f"Battery power rating ({units['s']})", f"{power:,.1f}"))
        rows.append((f"Battery energy capacity ({units['e']})", f"{energy:,.1f}"))
    return rows


def _summary_table(result: PowerFlowResult) -> str:
    rows = "".join(
        f"<tr><th>{html.escape(label)}</th><td>{html.escape(value)}</td></tr>"
        for label, value in summary_rows(result)
    )
    return f'<table class="summary"><caption>Run</caption>{rows}</table>'


class TotalsTable(NamedTuple):
    """Formatted system totals: ``rows`` are ``[label, unit, *values]``.

    ``muted`` holds the indices of rows that are zero throughout.
    """

    caption: str
    header: list[str]
    rows: list[list[str]]
    muted: tuple[int, ...] = ()


# Display order and labels for PowerFlowResult.system_totals() columns.
_TOTAL_LABELS = {
    "slack_p": "Net Active Load",
    "slack_q": "Net Reactive Load",
    "load_p": "Load P",
    "load_q": "Load Q",
    "generation_p": "Generation P",
    "generation_q": "Generation Q",
    "capacitor_q": "Capacitor Q",
    "battery_p": "Battery P (discharge +)",
    "battery_q": "Battery Q",
    "loss_p": "Losses P",
    "loss_q": "Losses Q",
}


def case_s_base(case) -> float | None:
    """The single ``s_base`` (VA) used across the case tables, else None."""
    if case is None:
        return None
    values: set[float] = set()
    for df in (case.bus_data, case.branch_data, case.gen_data):
        if df is not None and "s_base" in df.columns:
            values.update(df["s_base"].dropna().astype(float).unique())
    return values.pop() if len(values) == 1 else None


def totals_table(result: PowerFlowResult, per_unit: bool = False) -> TotalsTable | None:
    """System totals in kW/kvar when the case has one s_base, otherwise p.u.

    ``per_unit=True`` forces p.u. ``result`` must be in p.u.; it is scaled here.
    A row switches to MW/MWh when its values are large.

    Single-step results get one ``Value`` column; multi-step results get
    ``Min``/``Mean``/``Max`` over time steps. An ``Energy`` column (the total
    over the horizon, e.g. kWh) is added when the case has a time resolution.
    Returns None without totals.
    """
    totals = result.system_totals()
    if totals.empty:
        return None
    s_base = None if per_unit else case_s_base(result.case)
    scale, units = _power_units(result.case, per_unit)
    delta_t = result.case.delta_t if result.case is not None else None
    if s_base is not None:
        caption = f"System totals (s_base = {s_base / 1e3:,.0f} kVA)"
    else:
        caption = "System totals (p.u.)"
        if not per_unit:
            caption = "System totals (p.u.; no single s_base in case data)"

    if len(totals) == 1:
        stats = {"Value": totals.iloc[0]}
    else:
        stats = {"Min": totals.min(), "Mean": totals.mean(), "Max": totals.max()}

    rows, muted = [], []
    for column, label in _TOTAL_LABELS.items():
        if column not in totals.columns:
            continue
        part = column.rsplit("_", 1)[1]
        powers = [stat[column] * scale for stat in stats.values()]
        energy = totals[column].sum() * delta_t * scale if delta_t else None
        large = s_base is not None and (
            max(abs(p) for p in powers) >= 1e4
            or (energy is not None and abs(energy) >= 1e5)
        )
        shift = 1e-3 if large else 1.0
        power_unit = ("M" + units[part][1:]) if large else units[part]
        energy_unit = f"{power_unit}h" if s_base is not None else units["e"]
        decimals = 4 if s_base is None else (2 if large else 1)
        # Adding 0.0 after rounding turns -0.0 into 0.0.
        cells = [f"{round(p * shift, decimals) + 0.0:,.{decimals}f}" for p in powers]
        if delta_t:
            cells.append(
                f"{round(energy * shift, decimals) + 0.0:,.{decimals}f} {energy_unit}"
            )
        if all(abs(p) < 1e-9 for p in powers):
            muted.append(len(rows))
        rows.append([label, power_unit, *cells])
    header = ["Quantity", "Unit", *stats, *(["Energy"] if delta_t else [])]
    return TotalsTable(caption, header, rows, tuple(muted))


# ---------------------------------------------------------------------------
# Comparing several runs
# ---------------------------------------------------------------------------


def _run_metrics(result: PowerFlowResult) -> dict[str, str]:
    """Run summary plus mean system totals (with units) for one result."""
    metrics = {label: value for label, value in summary_rows(result) if label != "Case"}
    totals = totals_table(result)
    if totals is not None:
        column = totals.header.index("Mean" if "Mean" in totals.header else "Value")
        for label, unit, *values in totals.rows:
            metrics[f"{label} ({unit})"] = values[column - 2]
    return metrics


def _format_number(value: float, spec: str) -> str:
    return "–" if pd.isna(value) else format(value, spec)


def _difference_rows(
    runs: dict[str, PowerFlowResult], baseline: str
) -> list[list[str]]:
    """Formatted ``compare_runs`` rows, in kW/kvar when the baseline case has
    one ``s_base``."""
    diffs = compare_runs(runs, baseline)
    s_base = case_s_base(runs[baseline].case)
    scale = s_base / 1e3 if s_base is not None else 1.0
    units = (
        {"p": "kW", "q": "kvar"} if s_base is not None else {"p": "p.u.", "q": "p.u."}
    )
    rows = [
        [
            "Max |ΔV| vs baseline (p.u.)",
            *[_format_number(v, ".5f") for v in diffs.max_abs_dv],
        ],
        [
            "Mean |ΔV| vs baseline (p.u.)",
            *[_format_number(v, ".5f") for v in diffs.mean_abs_dv],
        ],
    ]
    for part in ("p", "q"):
        delta = diffs[f"slack_{part}_delta"] * scale
        percent = diffs[f"slack_{part}_delta_pct"]
        rows.append(
            [
                f"Substation {part.upper()} change vs baseline ({units[part]})",
                *[_format_number(v, "+,.2f") for v in delta],
            ]
        )
        rows.append(
            [
                f"Substation {part.upper()} change vs baseline (%)",
                *["–" if pd.isna(v) else f"{v:+.2f}%" for v in percent],
            ]
        )
    return rows


def comparison_table(
    runs: dict[str, PowerFlowResult], baseline: str
) -> tuple[list[str], list[list[str]]]:
    """``(header, rows)``: one column per run, one row per metric, then the
    differences from ``runs[baseline]``. Totals are means over time steps."""
    per_run = {label: _run_metrics(result) for label, result in runs.items()}
    metric_names: list[str] = []
    for metrics in per_run.values():
        metric_names += [m for m in metrics if m not in metric_names]
    rows = [
        [name, *[per_run[label].get(name, "–") for label in runs]]
        for name in metric_names
    ]
    header = [f"{label} (baseline)" if label == baseline else label for label in runs]
    return ["Metric", *header], rows + _difference_rows(runs, baseline)


def _titled(figures: list[go.Figure], label: str, default: str) -> list[go.Figure]:
    for fig in figures:
        fig.update_layout(title=f"{label}: {fig.layout.title.text or default}")
    return figures


def _voltage_comparison(
    same: dict[str, PowerFlowResult], case, baseline: str, t: int | None
) -> list[go.Figure]:
    figures = [plot_voltage_vs_distance(case, same, title="Voltage vs distance", t=t)]
    if baseline in same:
        figures.append(
            plot_voltage_vs_distance(
                case,
                same,
                title=f"Voltage difference from {baseline}",
                t=t,
                reference=baseline,
            )
        )
    return figures


def _flow_comparison(
    same: dict[str, PowerFlowResult], case, primary: str, t: int | None
) -> list[go.Figure]:
    figures = [
        plot_line_flow_vs_distance(
            case,
            same,
            title=f"{power_type.capitalize()} line flow vs distance",
            t=t,
            power_type=power_type,
        )
        for power_type in ("active", "reactive")
    ]
    branch_flows = same[primary].plot_power_flows(t=t)
    branch_flows.update_layout(title=f"{primary}: P and Q on each branch")
    return [*figures, branch_flows]


def comparison_tabs(
    runs: dict[str, PowerFlowResult],
    baseline: str,
    t: int | None = None,
    primary: str | None = None,
) -> dict[str, Callable[[], list[go.Figure]]]:
    """Comparison versions of ``report_tabs`` for several runs.

    Parameters
    ----------
    runs : dict of str to PowerFlowResult
        Labelled results.
    baseline : str
        Label that voltage differences are taken from.
    t : int, optional
        Time step for the distance profiles; None animates over time steps.
    primary : str, optional
        Label whose network the profiles are drawn on and whose per-branch
        flow chart and schedules are shown (default: ``baseline``). Profiles
        include only runs on that network.

    Returns
    -------
    dict
        ``{tab title: build}`` like ``report_tabs``. Timeseries, Voltages and
        Power Flows overlay the runs; other tabs show each run's own figures.
    """
    primary = primary or baseline
    same, _ = split_by_network(runs, primary)
    case = runs[primary].case
    tab_names: list[str] = []
    for result in runs.values():
        tab_names += [name for name in report_tabs(result) if name not in tab_names]

    tabs: dict[str, Callable[[], list[go.Figure]]] = {}
    for name in tab_names:
        if name == "Timeseries":
            tabs[name] = lambda: [plot_system_timeseries(runs)]
        elif name == "Voltages" and case is not None:
            tabs[name] = lambda: _voltage_comparison(same, case, baseline, t)
        elif name == "Power Flows" and case is not None:
            tabs[name] = lambda: _flow_comparison(same, case, primary, t)
        elif name == "Schedules":
            tabs[name] = report_tabs(runs[primary]).get(name, lambda: [])
        else:
            tabs[name] = _per_run_builder(name, runs, t)
    return tabs


def _per_run_builder(
    tab: str, runs: dict[str, PowerFlowResult], t: int | None
) -> Callable[[], list[go.Figure]]:
    """Builder showing each run's own figures for ``tab``, titled by label."""

    def build() -> list[go.Figure]:
        figures = []
        for label, result in runs.items():
            builder = report_tabs(result, t).get(tab)
            if builder is not None:
                figures += _titled(builder(), label, tab)
        return figures

    return build


def _totals_table_html(result: PowerFlowResult) -> str:
    table = totals_table(result)
    if table is None:
        return ""
    header = "".join(
        f'<th class="num">{html.escape(name)}</th>' if i > 1 else f"<th>{name}</th>"
        for i, name in enumerate(table.header)
    )
    rows = "".join(
        f"<tr><th>{html.escape(label)}</th><td>{unit}</td>"
        + "".join(f'<td class="num">{v}</td>' for v in values)
        + "</tr>"
        for label, unit, *values in table.rows
    )
    return (
        f'<table class="summary totals"><caption>{html.escape(table.caption)}'
        f"</caption><tr>{header}</tr>{rows}</table>"
    )


_STYLE = """
body { font-family: system-ui, sans-serif; margin: 0; background: #fff; color: #222; }
header { padding: 16px 24px; border-bottom: 1px solid #ddd; }
h1 { font-size: 1.4em; margin: 0 0 8px 0; }
.tables { display: flex; flex-wrap: wrap; gap: 16px 48px; align-items: flex-start; }
.note { font-size: 0.8em; color: #666; margin: 6px 0 0 0; }
table.summary { border-collapse: collapse; font-size: 0.9em; }
table.summary caption { text-align: left; font-weight: 600; padding-bottom: 4px; }
table.summary th { text-align: left; padding: 2px 16px 2px 0; color: #555; font-weight: 600; }
table.summary td { padding: 2px 16px 2px 0; }
table.summary .num { text-align: right; font-variant-numeric: tabular-nums; }
table.totals tr:first-child th { border-bottom: 1px solid #ddd; }
nav { display: flex; flex-wrap: wrap; gap: 4px; padding: 8px 24px 0 24px; border-bottom: 1px solid #ddd; }
nav button { border: 1px solid #ccc; border-bottom: none; background: #f4f4f4;
  padding: 6px 14px; cursor: pointer; border-radius: 4px 4px 0 0; font-size: 0.95em; }
nav button.active { background: #fff; font-weight: 600; position: relative; top: 1px; }
section.tab { display: none; padding: 16px 24px; }
section.tab.active { display: block; }
"""

# Plotly cannot size a plot drawn inside a hidden tab, so resize on show.
_TAB_SCRIPT = """
document.querySelectorAll("nav button").forEach(function (button) {
  button.addEventListener("click", function () {
    document.querySelectorAll("nav button, section.tab").forEach(function (el) {
      el.classList.remove("active");
    });
    button.classList.add("active");
    var section = document.getElementById(button.dataset.tab);
    section.classList.add("active");
    section.querySelectorAll(".plotly-graph-div").forEach(function (div) {
      Plotly.Plots.resize(div);
    });
  });
});
"""


def _tabs_html(
    tabs: dict[str, list[go.Figure]], include_plotlyjs: bool | str
) -> tuple[str, str]:
    """``(tab buttons, tab sections)`` HTML; plotly.js is included once."""
    buttons, sections = [], []
    plotlyjs = include_plotlyjs
    for i, (tab_name, figures) in enumerate(tabs.items()):
        active = " active" if i == 0 else ""
        buttons.append(
            f'<button class="{active.strip()}" data-tab="tab-{i}">'
            f"{html.escape(tab_name)}</button>"
        )
        divs = []
        for fig in figures:
            divs.append(
                pio.to_html(
                    fig,
                    full_html=False,
                    include_plotlyjs=plotlyjs,
                    default_height="600px",
                    config={"responsive": True},
                )
            )
            plotlyjs = False  # plotly.js only needs to load once
        sections.append(
            f'<section id="tab-{i}" class="tab{active}">{"".join(divs)}</section>'
        )
    return "".join(buttons), "".join(sections)


def _comparison_table_html(runs: dict[str, PowerFlowResult], baseline: str) -> str:
    header, rows = comparison_table(runs, baseline)
    head = "".join(
        f'<th class="num">{html.escape(h)}</th>' if i else f"<th>{h}</th>"
        for i, h in enumerate(header)
    )
    body = "".join(
        f"<tr><th>{html.escape(label)}</th>"
        + "".join(f'<td class="num">{html.escape(v)}</td>' for v in values)
        + "</tr>"
        for label, *values in rows
    )
    note = (
        "Totals are means over time steps. Differences are each run minus the "
        "baseline; |ΔV| covers every bus, phase and time step."
    )
    return (
        '<div><table class="summary totals"><caption>Runs compared</caption>'
        f'<tr>{head}</tr>{body}</table><p class="note">{html.escape(note)}</p></div>'
    )


def _as_runs(
    data: PowerFlowResult | dict[str, PowerFlowResult],
) -> dict[str, PowerFlowResult]:
    if isinstance(data, PowerFlowResult):
        return {"": data}
    if not data:
        raise ValueError("No results to report.")
    return dict(data)


def render_report_html(
    data: PowerFlowResult | dict[str, PowerFlowResult],
    include_plotlyjs: bool | str = True,
    baseline: str | None = None,
    t: int | None = None,
) -> str:
    """Render the report as an HTML string.

    Parameters
    ----------
    data : PowerFlowResult or dict of str to PowerFlowResult
        One result, or ``{label: result}`` for a comparison report: a table
        of every run with differences from ``baseline``, and tabs that
        overlay the runs (see ``comparison_tabs``).
    include_plotlyjs : bool or str
        Passed to ``plotly.io.to_html`` for the first figure: ``True`` embeds
        plotly.js (works offline, ~4.5 MB), ``"cdn"`` loads it from the web.
    baseline : str, optional
        Comparison reports only: label of the reference run (default: the
        first).
    t : int, optional
        Comparison reports only: draw the distance profiles at this time
        step. By default they animate over all steps, which makes large
        multi-step comparisons big (every frame holds every run).
    """
    runs = _as_runs(data)
    if len(runs) == 1:
        result = next(iter(runs.values()))
        tabs = build_report_figures(result)
        label = _case_label(result)
        title = f"DistOPF Report — {label}" if label else "DistOPF Report"
        header = _summary_table(result) + _totals_table_html(result)
    else:
        baseline = baseline or next(iter(runs))
        if baseline not in runs:
            raise ValueError(f"Baseline {baseline!r} is not one of {list(runs)}")
        tabs = {
            name: build()
            for name, build in comparison_tabs(runs, baseline, t=t).items()
        }
        title = f"DistOPF Report — {len(runs)} runs compared"
        header = _comparison_table_html(runs, baseline)
    if not tabs:
        raise RuntimeError("Result has no data to plot.")
    buttons, sections = _tabs_html(tabs, include_plotlyjs)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{_STYLE}</style>
</head>
<body>
<header>
<h1>{html.escape(title)}</h1>
<div class="tables">{header}</div>
</header>
<nav>{buttons}</nav>
{sections}
<script>{_TAB_SCRIPT}</script>
</body>
</html>
"""


def write_report(
    data: PowerFlowResult | dict[str, PowerFlowResult],
    path: Path | str = "distopf_report.html",
    include_plotlyjs: bool | str = True,
    open_browser: bool = False,
    baseline: str | None = None,
    t: int | None = None,
) -> Path:
    """Write a self-contained HTML report and return its path.

    Parameters
    ----------
    data : PowerFlowResult or dict of str to PowerFlowResult
        One result, or ``{label: result}`` to compare runs.
    path : Path or str
        Output file. Parent directories are created if needed.
    include_plotlyjs : bool or str
        ``True`` (default) embeds plotly.js so the file works offline;
        ``"cdn"`` keeps the file small but needs internet access to render.
    open_browser : bool
        Open the written file in the default web browser.
    baseline : str, optional
        Comparison reports only: label of the reference run (default: the
        first).
    t : int, optional
        Comparison reports only: draw distance profiles at one time step
        instead of animating them (much smaller files).

    Examples
    --------
    >>> write_report({"base": base_result, "load x1.2": heavy_result}, "compare.html")
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    html_text = render_report_html(data, include_plotlyjs, baseline=baseline, t=t)
    path.write_text(html_text, encoding="utf-8")
    if open_browser:
        webbrowser.open(path.resolve().as_uri())
    return path


__all__ = [
    "TotalsTable",
    "build_report_figures",
    "comparison_table",
    "comparison_tabs",
    "render_report_html",
    "report_tabs",
    "case_summary_rows",
    "run_rows",
    "solver_rows",
    "summary_rows",
    "totals_table",
    "write_report",
]
