"""Static, self-contained HTML report for a PowerFlowResult.

The report is a single HTML file with a summary header and one tab per plot
group. It needs no server, so it can be shared or archived next to
``PowerFlowResult.save()`` output.
"""

from __future__ import annotations

import html
import webbrowser
from pathlib import Path
from typing import Callable, NamedTuple

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from distopf.plot import (
    plot_line_flow_vs_distance,
    plot_system_timeseries,
    plot_voltage_vs_distance,
)
from distopf.results import PHASE_COLUMNS, PowerFlowResult
from distopf.utils.results_comparison import compare_runs, split_by_network


def _has_rows(df: pd.DataFrame | None) -> bool:
    return df is not None and len(df) > 0


def _is_multi_step(df: pd.DataFrame | None) -> bool:
    return df is not None and "t" in df.columns and df["t"].nunique() > 1


def _network_figures(result: PowerFlowResult) -> list[go.Figure]:
    network = result.plot_network()
    network.update_layout(height=800)
    return [network]


def _flow_profile_figures(result: PowerFlowResult) -> list[go.Figure]:
    return [
        result.plot_line_flow_vs_distance(
            power_type=power_type,
            title=f"{power_type.capitalize()} Line Flow vs Distance from Source",
        )
        for power_type in ("active", "reactive")
    ]


def report_tabs(
    result: PowerFlowResult,
) -> dict[str, Callable[[], list[go.Figure]]]:
    """Return ``{tab title: build}`` for every plot group the result has data for.

    Each ``build()`` returns that tab's figures. Building is deferred so callers
    such as the Dash dashboard only pay for the tab being shown.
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
        tabs["Voltages"] = lambda: [result.plot_voltage_vs_distance()]
    elif has_voltages:  # without a case there is no topology to measure distance
        tabs["Voltages"] = lambda: [result.plot_voltages()]
    if has_flows and case is not None:
        tabs["Power Flows"] = lambda: [
            *_flow_profile_figures(result),
            result.plot_power_flows(),
        ]
    elif has_flows:
        tabs["Power Flows"] = lambda: [result.plot_power_flows()]
    if _has_rows(result.active_power_generation) and _has_rows(
        result.reactive_power_generation
    ):
        tabs["Generators"] = lambda: [result.plot_gens()]
    if _has_rows(result.battery_active_power) and _has_rows(result.soc):
        tabs["Batteries"] = lambda: [result.plot_batteries()]
    if case is not None and _has_rows(case.schedules):
        tabs["Schedules"] = lambda: [case.plot_schedules()]
    return tabs


def build_report_figures(result: PowerFlowResult) -> dict[str, list[go.Figure]]:
    """Return ``{tab title: figures}`` for every plot the result has data for."""
    return {name: build() for name, build in report_tabs(result).items()}


def _voltage_range(v: pd.DataFrame | None) -> str:
    if v is None or len(v) == 0:
        return "n/a"
    values = v[[c for c in PHASE_COLUMNS if c in v.columns]].astype(float)
    return f"{values.min().min():.4f} – {values.max().max():.4f}"


def _case_label(result: PowerFlowResult) -> str | None:
    """``result.case_name``, else the case's name."""
    if result.case_name:
        return result.case_name
    return result.case.name if result.case is not None else None


def _step_range(v: pd.DataFrame | None) -> str:
    """First and last time step of a result table, e.g. ``12 to 15``."""
    if v is None or "t" not in v.columns or len(v) == 0:
        return "0"
    first, last = int(v["t"].min()), int(v["t"].max())
    return str(first) if first == last else f"{first} to {last}"


def summary_rows(
    result: PowerFlowResult, voltage_unit: str = "p.u."
) -> list[tuple[str, str]]:
    """Label/value pairs describing the run (solver, status, objective, ...).

    Status is a dash for power flow runs, which have no solver status.
    ``voltage_unit`` only labels the voltage range; pass a result whose
    voltages are in that unit.
    """
    v = result.voltages
    is_opf = result.result_type == "opf"
    status = (result.termination_condition or result.solver_status) if is_opf else "–"
    rows = [
        ("Case", _case_label(result) or "n/a"),
        ("Solver", result.solver),
        ("Result type", result.result_type),
        ("Converged", str(result.converged)),
        ("Status", status),
    ]
    if result.objective_value is not None:
        rows.append(("Objective", f"{result.objective_value:.6g}"))
    if result.solve_time is not None:
        rows.append(("Solve time", f"{result.solve_time:.3f} s"))
    rows.append(("Step range", _step_range(v)))
    rows.append((f"Voltage range ({voltage_unit})", _voltage_range(v)))
    return rows


def _summary_table(result: PowerFlowResult) -> str:
    rows = "".join(
        f"<tr><th>{html.escape(label)}</th><td>{html.escape(value)}</td></tr>"
        for label, value in summary_rows(result)
    )
    return f'<table class="summary"><caption>Run</caption>{rows}</table>'


class TotalsTable(NamedTuple):
    """Formatted system totals: ``rows`` are ``[label, unit, *values]``."""

    caption: str
    header: list[str]
    rows: list[list[str]]


# Display order and labels for PowerFlowResult.system_totals() columns.
_TOTAL_LABELS = {
    "slack_p": "Slack bus P",
    "slack_q": "Slack bus Q",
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

    ``per_unit=True`` forces p.u.

    Single-step results get one ``Value`` column; multi-step results get
    ``Min``/``Mean``/``Max`` over time steps. Returns None without totals.
    """
    totals = result.system_totals()
    if totals.empty:
        return None
    s_base = None if per_unit else case_s_base(result.case)
    if s_base is not None:
        scale, decimals, number_format = s_base / 1e3, 1, "{:,.1f}"
        units = {"p": "kW", "q": "kvar"}
        caption = f"System totals (s_base = {s_base / 1e3:,.0f} kVA)"
    else:
        scale, decimals, number_format = 1.0, 4, "{:.4f}"
        units = {"p": "p.u.", "q": "p.u."}
        caption = "System totals (p.u.)"
        if not per_unit:
            caption = "System totals (p.u.; no single s_base in case data)"

    if len(totals) == 1:
        stats = {"Value": totals.iloc[0]}
    else:
        stats = {"Min": totals.min(), "Mean": totals.mean(), "Max": totals.max()}

    rows = []
    for column, label in _TOTAL_LABELS.items():
        if column not in totals.columns:
            continue
        unit = units[column.rsplit("_", 1)[1]]
        # Adding 0.0 after rounding turns -0.0 into 0.0.
        values = [
            number_format.format(round(stat[column] * scale, decimals) + 0.0)
            for stat in stats.values()
        ]
        rows.append([label, unit, *values])
    return TotalsTable(caption, ["Quantity", "Unit", *stats], rows)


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
                f"Slack {part.upper()} Δ vs baseline ({units[part]})",
                *[_format_number(v, "+,.2f") for v in delta],
            ]
        )
        rows.append(
            [
                f"Slack {part.upper()} Δ vs baseline (%)",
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
    branch_flows = same[primary].plot_power_flows()
    branch_flows.update_layout(title=f"{primary}: power flow by branch")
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
            tabs[name] = _per_run_builder(name, runs)
    return tabs


def _per_run_builder(
    tab: str, runs: dict[str, PowerFlowResult]
) -> Callable[[], list[go.Figure]]:
    """Builder showing each run's own figures for ``tab``, titled by label."""

    def build() -> list[go.Figure]:
        figures = []
        for label, result in runs.items():
            builder = report_tabs(result).get(tab)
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
    "summary_rows",
    "totals_table",
    "write_report",
]
