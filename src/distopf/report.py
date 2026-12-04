"""Static, self-contained HTML report for a PowerFlowResult.

The report is a single HTML file with a summary header and one tab per plot
group. It needs no server, so it can be shared or archived next to
``PowerFlowResult.save()`` output.
"""

from __future__ import annotations

import html
import webbrowser
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from distopf.results import PowerFlowResult

_PHASE_COLUMNS = ["a", "b", "c", "s1", "s2"]


def _has_rows(df: pd.DataFrame | None) -> bool:
    return df is not None and len(df) > 0


def _is_multi_step(df: pd.DataFrame | None) -> bool:
    return df is not None and "t" in df.columns and df["t"].nunique() > 1


def build_report_figures(result: PowerFlowResult) -> dict[str, list[go.Figure]]:
    """Return ``{tab title: figures}`` for every plot the result has data for."""
    from distopf import plot

    case = result.case
    p_flow, q_flow = result.active_power_flows, result.reactive_power_flows
    has_flows = _has_rows(p_flow) and _has_rows(q_flow)
    tabs: dict[str, list[go.Figure]] = {}

    if case is not None and _has_rows(result.voltages):
        network = result.plot_network()
        network.update_layout(height=800)
        tabs["Network"] = [network]
    if _is_multi_step(result.voltages):
        tabs["Timeseries"] = [plot.plot_system_timeseries(result)]
    if _has_rows(result.voltages):
        tabs["Voltages"] = [result.plot_voltages()]
    if has_flows:
        tabs["Power Flows"] = [result.plot_power_flows()]
    if _has_rows(result.active_power_generation) and _has_rows(
        result.reactive_power_generation
    ):
        tabs["Generators"] = [result.plot_gens()]
    if _has_rows(result.battery_active_power) and _has_rows(result.soc):
        tabs["Batteries"] = [result.plot_batteries()]
    if case is not None and _has_rows(case.schedules):
        tabs["Schedules"] = [case.plot_schedules()]
    if case is not None and _has_rows(result.voltages):
        profiles = [result.plot_voltage_vs_distance()]
        if has_flows:
            for power_type in ("active", "reactive"):
                profiles.append(
                    result.plot_line_flow_vs_distance(
                        power_type=power_type,
                        title=f"{power_type.capitalize()} Line Flow vs Distance from Source",
                    )
                )
        tabs["Profiles"] = profiles
    return tabs


def _voltage_range(v: pd.DataFrame | None) -> str:
    if v is None or len(v) == 0:
        return "n/a"
    values = v[[c for c in _PHASE_COLUMNS if c in v.columns]].astype(float)
    return f"{values.min().min():.4f} – {values.max().max():.4f}"


def _case_label(result: PowerFlowResult) -> str | None:
    """``result.case_name``, else the case's source folder/file name."""
    if result.case_name:
        return result.case_name
    source = getattr(result.case, "_source_path", None)
    return Path(source).name if source else None


def _summary_rows(result: PowerFlowResult) -> list[tuple[str, str]]:
    """Label/value pairs shown in the report header."""
    v = result.voltages
    n_steps = v["t"].nunique() if v is not None and "t" in v.columns else 1
    rows = [
        ("Case", _case_label(result) or "n/a"),
        ("Solver", result.solver),
        ("Result type", result.result_type),
        ("Converged", str(result.converged)),
        ("Status", result.termination_condition or result.solver_status),
    ]
    if result.objective_value is not None:
        rows.append(("Objective", f"{result.objective_value:.6g}"))
    if result.solve_time is not None:
        rows.append(("Solve time", f"{result.solve_time:.3f} s"))
    rows.append(("Time steps", str(n_steps)))
    rows.append(("Voltage range (p.u.)", _voltage_range(v)))
    return rows


def _summary_table(result: PowerFlowResult) -> str:
    rows = "".join(
        f"<tr><th>{html.escape(label)}</th><td>{html.escape(value)}</td></tr>"
        for label, value in _summary_rows(result)
    )
    return f'<table class="summary"><caption>Run</caption>{rows}</table>'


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


def _case_s_base(case) -> float | None:
    """The single ``s_base`` (VA) used across the case tables, else None."""
    if case is None:
        return None
    values: set[float] = set()
    for df in (case.bus_data, case.branch_data, case.gen_data):
        if df is not None and "s_base" in df.columns:
            values.update(df["s_base"].dropna().astype(float).unique())
    return values.pop() if len(values) == 1 else None


def _totals_table(result: PowerFlowResult) -> str:
    """System totals in kW/kvar when the case has one s_base, otherwise p.u."""
    totals = result.system_totals()
    if totals.empty:
        return ""
    s_base = _case_s_base(result.case)
    if s_base is not None:
        scale, decimals, number_format = s_base / 1e3, 1, "{:,.1f}"
        units = {"p": "kW", "q": "kvar"}
        caption = f"System totals (s_base = {s_base / 1e3:,.0f} kVA)"
    else:
        scale, decimals, number_format = 1.0, 4, "{:.4f}"
        units = {"p": "p.u.", "q": "p.u."}
        caption = "System totals (p.u.; no single s_base in case data)"

    if len(totals) == 1:
        stats = {"Value": totals.iloc[0]}
    else:
        stats = {"Min": totals.min(), "Mean": totals.mean(), "Max": totals.max()}

    header = "<tr><th>Quantity</th><th>Unit</th>"
    header += "".join(f'<th class="num">{name}</th>' for name in stats) + "</tr>"
    rows = []
    for column, label in _TOTAL_LABELS.items():
        if column not in totals.columns:
            continue
        # Adding 0.0 after rounding turns -0.0 into 0.0.
        cells = "".join(
            f'<td class="num">'
            f"{number_format.format(round(values[column] * scale, decimals) + 0.0)}</td>"
            for values in stats.values()
        )
        unit = units[column.rsplit("_", 1)[1]]
        rows.append(f"<tr><th>{label}</th><td>{unit}</td>{cells}</tr>")
    return (
        f'<table class="summary totals"><caption>{html.escape(caption)}</caption>'
        f"{header}{''.join(rows)}</table>"
    )


_STYLE = """
body { font-family: system-ui, sans-serif; margin: 0; background: #fff; color: #222; }
header { padding: 16px 24px; border-bottom: 1px solid #ddd; }
h1 { font-size: 1.4em; margin: 0 0 8px 0; }
.tables { display: flex; flex-wrap: wrap; gap: 16px 48px; align-items: flex-start; }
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


def render_report_html(
    result: PowerFlowResult, include_plotlyjs: bool | str = True
) -> str:
    """Render the report as an HTML string.

    Parameters
    ----------
    result : PowerFlowResult
    include_plotlyjs : bool or str
        Passed to ``plotly.io.to_html`` for the first figure: ``True`` embeds
        plotly.js (works offline, ~4.5 MB), ``"cdn"`` loads it from the web.
    """
    tabs = build_report_figures(result)
    if not tabs:
        raise RuntimeError("Result has no data to plot.")
    label = _case_label(result)
    title = f"DistOPF Report — {label}" if label else "DistOPF Report"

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
<div class="tables">{_summary_table(result)}{_totals_table(result)}</div>
</header>
<nav>{"".join(buttons)}</nav>
{"".join(sections)}
<script>{_TAB_SCRIPT}</script>
</body>
</html>
"""


def write_report(
    result: PowerFlowResult,
    path: Path | str = "distopf_report.html",
    include_plotlyjs: bool | str = True,
    open_browser: bool = False,
) -> Path:
    """Write a self-contained HTML report of ``result`` and return its path.

    Parameters
    ----------
    result : PowerFlowResult
    path : Path or str
        Output file. Parent directories are created if needed.
    include_plotlyjs : bool or str
        ``True`` (default) embeds plotly.js so the file works offline;
        ``"cdn"`` keeps the file small but needs internet access to render.
    open_browser : bool
        Open the written file in the default web browser.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report_html(result, include_plotlyjs), encoding="utf-8")
    if open_browser:
        webbrowser.open(path.resolve().as_uri())
    return path


__all__ = ["build_report_figures", "render_report_html", "write_report"]
