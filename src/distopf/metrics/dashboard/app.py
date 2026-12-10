"""Dash app for exploring EENS live: no OPF, just re-evaluate on every change.

Data flow (no callback loops):

    case-select          -> tables, battery note, time-step slider
    soc-all, fault-rate-all -> fill one column of their table
    tables + repair inputs + time step + color-by + time-series metric
                         -> KPIs, figures, status

The callback bodies are plain module functions so tests can call them
without a browser.
"""

from __future__ import annotations

import threading
import webbrowser
from typing import Any

from dash import Dash, Input, Output, State, no_update

from distopf.metrics.dashboard.figures import (
    color_range,
    format_kwh,
    network_figure,
    timeseries_figure,
)
from distopf.metrics.dashboard.layout import build_layout, repair_time_label
from distopf.metrics.dashboard.math_panel import math_panel
from distopf.metrics.dashboard.state import (
    CaseData,
    Scenario,
    default_scenario,
    eens_case_names,
    empty_batteries,
    evaluate,
    load_case_data,
    math_detail,
)

MAX_STEP_MARKS = 8


# ---------------------------------------------------------------------------
# Table rows
# ---------------------------------------------------------------------------


def battery_rows(data: CaseData, scenario: Scenario) -> list[dict[str, Any]]:
    """One row per battery: device, bus name, usable energy (kWh), SOC %."""
    bus_names = dict(zip(data.bus_data["id"], data.bus_data["name"]))
    rows = []
    for battery in data.inputs.batteries.to_dict("records"):
        usable_kwh = (battery["e_max"] - battery["e_min"]) * data.kwh_per_pu
        rows.append(
            {
                "device": battery["device"],
                "bus": str(bus_names[battery["bus"]]),
                "usable_kwh": round(float(usable_kwh), 1),
                "soc_percent": scenario.soc_percent[battery["device"]],
            }
        )
    return rows


def zone_rows(data: CaseData, scenario: Scenario) -> list[dict[str, Any]]:
    """One row per protection zone: zone id, line length (km), fault rate."""
    zones = data.inputs.zones
    return [
        {
            "zone": zone,
            "length_km": round(zones.length[zone], 3),
            "fault_rate": scenario.fault_rate[zone],
        }
        for zone in zones.zones
    ]


def fill_column(rows: list[dict], column: str, value: float | None):
    """Rows with column set to value in every row (no_update while value is empty)."""
    if value is None:
        return no_update
    return [{**row, column: value} for row in rows]


# ---------------------------------------------------------------------------
# Callback bodies
# ---------------------------------------------------------------------------


def load_case_view(case_name: str) -> tuple:
    """Controls for a newly selected case, reset to its default scenario.

    Returns (battery rows, zone rows, battery note, step max, step marks, step,
    total feeder length text).
    """
    data = load_case_data(case_name)
    scenario = default_scenario(data)
    times = data.inputs.times
    every = max(1, len(times) // MAX_STEP_MARKS)
    marks = {i: str(t) for i, t in enumerate(times) if i % every == 0}
    note = "" if len(data.inputs.batteries) else "This case has no batteries."
    feeder_km = sum(data.inputs.zones.length.values())
    return (
        battery_rows(data, scenario),
        zone_rows(data, scenario),
        note,
        len(times) - 1,
        marks,
        0,
        f"{feeder_km:,.1f}",
    )


def repair_fields(distribution: str) -> tuple[str, dict]:
    """Repair time label and sigma field style (sigma is only for lognormal)."""
    sigma_style = {} if distribution == "lognormal" else {"display": "none"}
    return repair_time_label(distribution), sigma_style


def _required_number(value: Any, what: str) -> float:
    if value is None or value == "":
        raise ValueError(f"{what} is empty.")
    return float(value)


def scenario_from_inputs(
    battery_data: list[dict],
    zone_data: list[dict],
    repair_distribution: str,
    repair_time_h: Any,
    repair_sigma: Any,
    switching_time_h: Any,
    island_model: str,
) -> Scenario:
    """Scenario from the table rows and repair inputs; ValueError on bad input."""
    soc_percent = {}
    for row in battery_data:
        soc = _required_number(row["soc_percent"], f"SOC % of {row['device']}")
        if not 0 <= soc <= 100:
            raise ValueError(f"SOC % of {row['device']} must be between 0 and 100.")
        soc_percent[row["device"]] = soc
    fault_rate = {}
    for row in zone_data:
        rate = _required_number(row["fault_rate"], f"Fault rate of zone {row['zone']}")
        if rate < 0:
            raise ValueError(f"Fault rate of zone {row['zone']} must be >= 0.")
        fault_rate[int(row["zone"])] = rate
    # Sigma only shapes the lognormal; keep the Scenario default otherwise.
    sigma = Scenario.repair_sigma
    if repair_distribution == "lognormal":
        sigma = _required_number(repair_sigma, "Repair sigma")
    return Scenario(
        soc_percent=soc_percent,
        fault_rate=fault_rate,
        repair_distribution=repair_distribution,
        repair_time_h=_required_number(repair_time_h, "Repair time"),
        repair_sigma=sigma,
        switching_time_h=_required_number(switching_time_h, "Switching time"),
        island_model=island_model,
    )


def update_view(
    case_name: str,
    step: int,
    battery_data: list[dict],
    zone_data: list[dict],
    repair_distribution: str,
    repair_time_h: Any,
    repair_sigma: Any,
    switching_time_h: Any,
    island_model: str,
    color_by: str,
    timeseries_metric: str,
) -> tuple:
    """Evaluate the scenario and redraw.

    Returns (step risk, total day risk, annualized, EENS per fault, faults per
    year, network figure, time-series figure, math tab content, status text,
    status class). The day risk is the sum of the step risks over all time
    steps. On invalid input only the status changes and the last values stay.
    """
    try:
        scenario = scenario_from_inputs(
            battery_data,
            zone_data,
            repair_distribution,
            repair_time_h,
            repair_sigma,
            switching_time_h,
            island_model,
        )
    except ValueError as exc:
        return (*[no_update] * 8, str(exc), "status error")
    data = load_case_data(case_name)
    frame = evaluate(data, scenario)
    row = frame.iloc[step]
    detail = math_detail(data, scenario, step)
    day_risk = frame["step_risk"].sum()
    # The color scale does not move with the battery SOC: it ends at the value
    # the same scenario gives with empty batteries.
    worst_row = evaluate(data, empty_batteries(scenario), steps=[step]).iloc[0]
    scale = color_range(data, worst_row, scenario, color_by)
    return (
        format_kwh(row["step_risk"]),
        format_kwh(day_risk),
        format_kwh(row["annualized"]),
        format_kwh(row["conditional"]),
        f"{detail.total_faults_per_year:,.2f}",
        network_figure(data, row, scenario, color_by, scale),
        timeseries_figure(frame, step, timeseries_metric),
        math_panel(detail, scenario, day_risk),
        f"{data.name}, time step {frame.index[step]}",
        "status",
    )


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


def create_app(case: str | None = None) -> Dash:
    """Build the Dash app; case is a name from eens_case_names() (default: first)."""
    case_names = eens_case_names()
    if not case_names:
        raise ValueError("No built-in case has line lengths for EENS.")
    if case is None:
        case = case_names[0]
    if case not in case_names:
        raise ValueError(f"Unknown EENS case {case!r}; choose one of {case_names}.")

    app = Dash(__name__, title="DistOPF EENS")
    app.layout = build_layout(case_names, case)

    app.callback(
        Output("battery-table", "data"),
        Output("zone-table", "data"),
        Output("battery-note", "children"),
        Output("time-step", "max"),
        Output("time-step", "marks"),
        Output("time-step", "value"),
        Output("kpi-feeder-km", "children"),
        Input("case-select", "value"),
    )(load_case_view)

    @app.callback(
        Output("battery-table", "data", allow_duplicate=True),
        Input("soc-all", "value"),
        State("battery-table", "data"),
        prevent_initial_call=True,
    )
    def fill_soc(value, rows):
        return fill_column(rows, "soc_percent", value)

    @app.callback(
        Output("zone-table", "data", allow_duplicate=True),
        Input("fault-rate-all", "value"),
        State("zone-table", "data"),
        prevent_initial_call=True,
    )
    def fill_fault_rate(value, rows):
        return fill_column(rows, "fault_rate", value)

    app.callback(
        Output("repair-time-label", "children"),
        Output("repair-sigma-field", "style"),
        Input("repair-distribution", "value"),
    )(repair_fields)

    app.callback(
        Output("kpi-step-risk", "children"),
        Output("kpi-day-risk", "children"),
        Output("kpi-annualized", "children"),
        Output("kpi-conditional", "children"),
        Output("kpi-faults-per-year", "children"),
        Output("network", "figure"),
        Output("timeseries", "figure"),
        Output("math", "children"),
        Output("status", "children"),
        Output("status", "className"),
        # The case is State: a case change refreshes the tables, and that
        # refresh triggers this callback with matching rows.
        State("case-select", "value"),
        Input("time-step", "value"),
        Input("battery-table", "data"),
        Input("zone-table", "data"),
        Input("repair-distribution", "value"),
        Input("repair-time", "value"),
        Input("repair-sigma", "value"),
        Input("switching-time", "value"),
        Input("island-model", "value"),
        Input("color-by", "value"),
        Input("timeseries-metric", "value"),
    )(update_view)

    return app


def run_eens_dashboard(
    case: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8050,
    open_browser: bool = True,
    **run_kwargs: Any,
) -> None:
    """Start the EENS dashboard server (blocks until stopped).

    case is a name from eens_case_names(); run_kwargs go to ``Dash.run``.
    """
    app = create_app(case)
    if open_browser:
        url = f"http://{host}:{port}/"
        threading.Timer(1.0, webbrowser.open, args=[url]).start()
    app.run(host=host, port=port, use_reloader=False, **run_kwargs)
