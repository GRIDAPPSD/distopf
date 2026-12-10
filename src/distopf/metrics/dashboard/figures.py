"""Plotly figures for the EENS dashboard (pure functions, no Dash callbacks).

Bus positions are x = longitude, y = latitude from bus_data (the convention of
distopf.plot), drawn at equal aspect. Buses without coordinates, and branches
touching them, are left out.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

from distopf.metrics.dashboard.state import CaseData, Scenario

# The first option is the dashboard default.
COLOR_BY_OPTIONS = {
    "eens_zone": "EENS in zone (kWh)",
    "eens_zone_percent": "EENS in zone (% of its load)",
    "ens_if_faulted": "Loss if zone faults (kWh)",
    "risk": "Fault risk (kWh/yr)",
}
# Columns of state.evaluate(...) that the time-series plot can show.
TIMESERIES_OPTIONS = {
    "step_risk": "Step risk (kWh)",
    "conditional": "EENS per fault (kWh)",
}

FONT_FAMILY = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"
COLORSCALE = "YlOrRd"  # sequential: higher values (worse) are darker red
CLOSED_SWITCH_COLOR = "#1f2328"
OPEN_SWITCH_COLOR = "#0969da"
BATTERY_COLOR = "#1a7f37"


def format_kwh(value: float) -> str:
    """Whole numbers with separators for large values, 3 significant digits else."""
    if abs(value) >= 100:
        return f"{value:,.0f}"
    return f"{value:.3g}"


def zone_metric(
    data: CaseData, row: pd.Series, scenario: Scenario, color_by: str
) -> dict[int, float]:
    """Value per zone id for color_by.

    row is one row of state.evaluate(...) (kWh). Per zone k:

    * "eens_zone": row[f"ens_at_zone_{k}"], the expected energy lost at zone
      k's customers in this step, over every fault that could hurt them;
    * "eens_zone_percent": that as a percentage of zone k's load energy in
      the step (0 for a zone with no load);
    * "ens_if_faulted": row[f"ens_fault_zone_{k}"], the energy lost anywhere
      if zone k faults;
    * "risk": fault_rate_k * length_k * that ENS (kWh/yr), with fault_rate_k
      from scenario.fault_rate.
    """
    if color_by not in COLOR_BY_OPTIONS:
        raise ValueError(f"color_by must be one of {list(COLOR_BY_OPTIONS)}")
    zones = data.inputs.zones
    values = {}
    for zone in zones.zones:
        if color_by == "eens_zone":
            value = float(row[f"ens_at_zone_{zone}"])
        elif color_by == "eens_zone_percent":
            load_energy = float(row[f"load_energy_zone_{zone}"])
            lost = float(row[f"ens_at_zone_{zone}"])
            value = 100 * lost / load_energy if load_energy > 0 else 0.0
        else:
            value = float(row[f"ens_fault_zone_{zone}"])
            if color_by == "risk":
                value *= scenario.fault_rate.get(zone, 0.0) * zones.length[zone]
        values[zone] = value
    return values


def color_range(
    data: CaseData, worst_row: pd.Series, scenario: Scenario, color_by: str
) -> tuple[float, float]:
    """Fixed colour range for color_by: 0 to the largest zone value of worst_row,
    the row of state.evaluate(...) with every battery empty. Stored energy can
    only lower a zone's value, so the scale never saturates."""
    return 0.0, max(zone_metric(data, worst_row, scenario, color_by).values())


def network_figure(
    data: CaseData,
    row: pd.Series,
    scenario: Scenario,
    color_by: str,
    value_range: tuple[float, float] | None = None,
) -> go.Figure:
    """Feeder map: buses and branches colored by zone_metric, with a colorbar.

    value_range is the (min, max) of the color scale; by default it spans the
    values drawn, so it changes with them (see color_range for a fixed one).

    Closed switches and normally-open (status OPEN) tie switches are drawn
    distinctly and appear in the legend; battery buses are marked. Bus hover
    shows bus name, zone and the metric value.

    Traces, in order: "Zone <k>" lines (one per zone, no legend), "Closed
    switch" lines and markers, "Open tie switch" lines and markers, "Buses"
    (with the colorbar), "Battery", "Substation". The line and marker traces
    of a switch kind share a legendgroup, so the legend toggles both.
    """
    metric = zone_metric(data, row, scenario, color_by)
    label = COLOR_BY_OPTIONS[color_by]
    cmin, cmax = value_range or (min(metric.values()), max(metric.values()))
    if cmax <= cmin:
        cmax = cmin + 1.0  # flat metric: avoid a zero-width color range

    bus_zone = data.inputs.zones.bus_zone
    buses = _bus_positions(data.bus_data)
    branches = _branch_positions(data.branch_data, buses)
    is_switch = branches["type"].astype(str).str.lower() == "switch"
    is_open = branches["status"].astype(str).str.upper() == "OPEN"
    lines = branches.loc[~is_switch]
    line_zone = lines["fb"].map(bus_zone)

    traces = []
    for zone in sorted(metric):
        in_zone = lines.loc[line_zone == zone]
        color = _metric_color(metric[zone], cmin, cmax)
        traces.append(
            go.Scatter(
                x=_segments(in_zone["x0"], in_zone["x1"]),
                y=_segments(in_zone["y0"], in_zone["y1"]),
                mode="lines",
                line=dict(color=color, width=2.5),
                name=f"Zone {zone}",
                showlegend=False,
                hoverinfo="skip",
            )
        )
    traces += _switch_traces(
        branches.loc[is_switch & ~is_open],
        name="Closed switch",
        color=CLOSED_SWITCH_COLOR,
        dash="solid",
        symbol="square",
    )
    traces += _switch_traces(
        branches.loc[is_switch & is_open],
        name="Open tie switch",
        color=OPEN_SWITCH_COLOR,
        dash="dash",
        symbol="square-open",
    )

    zone_of_bus = buses["id"].map(bus_zone)
    bus_value = zone_of_bus.map(metric)
    hover = [
        f"<b>{name}</b><br>Zone {zone}<br>{label}: {format_kwh(value)}"
        for name, zone, value in zip(buses["name"], zone_of_bus, bus_value)
    ]
    traces.append(
        go.Scatter(
            x=buses["x"],
            y=buses["y"],
            mode="markers",
            name="Buses",
            showlegend=False,
            text=hover,
            hovertemplate="%{text}<extra></extra>",
            marker=dict(
                size=7,
                color=bus_value,
                colorscale=COLORSCALE,
                cmin=cmin,
                cmax=cmax,
                line=dict(color="#57606a", width=0.5),
                colorbar=dict(title=dict(text=label, side="right"), thickness=12),
            ),
        )
    )

    batteries = data.inputs.batteries.merge(
        buses, left_on="bus", right_on="id", how="inner"
    )
    traces.append(
        go.Scatter(
            x=batteries["x"],
            y=batteries["y"],
            mode="markers",
            name="Battery",
            text=[
                f"<b>{device}</b><br>Bus {bus}"
                for device, bus in zip(batteries["device"], batteries["name"])
            ],
            hovertemplate="%{text}<extra></extra>",
            marker=dict(
                symbol="triangle-up",
                size=13,
                color=BATTERY_COLOR,
                line=dict(color="white", width=1),
            ),
        )
    )

    swing = buses.loc[buses["bus_type"].astype(str).str.upper() == "SWING"]
    traces.append(
        go.Scatter(
            x=swing["x"],
            y=swing["y"],
            mode="markers",
            name="Substation",
            text=[f"<b>{name}</b><br>Substation (source)" for name in swing["name"]],
            hovertemplate="%{text}<extra></extra>",
            marker=dict(
                symbol="star", size=16, color="#8250df", line=dict(color="white")
            ),
        )
    )

    fig = go.Figure(data=traces)
    _apply_style(fig, uirevision=data.name)  # new case resets the zoom
    fig.update_layout(
        legend=dict(orientation="h", x=0, y=1, yanchor="bottom"),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
        dragmode="pan",
        hovermode="closest",
    )
    return fig


def timeseries_figure(frame: pd.DataFrame, step: int, metric: str) -> go.Figure:
    """One column of frame (index "t") over the time steps, chosen by metric
    (a key of TIMESERIES_OPTIONS), with the selected step position highlighted."""
    if metric not in TIMESERIES_OPTIONS:
        raise ValueError(f"metric must be one of {list(TIMESERIES_OPTIONS)}")
    label = TIMESERIES_OPTIONS[metric]
    t_selected = frame.index[step]
    value_selected = frame[metric].iloc[step]
    # Step risk can be well below 1 kWh, so hover shows 3 significant digits.
    hover = "t = %{x}<br>%{y:,.3~r} kWh<extra></extra>"
    fig = go.Figure(
        data=[
            go.Scatter(
                x=frame.index,
                y=frame[metric],
                mode="lines+markers",
                name=label,
                line=dict(color="#0969da", width=2),
                marker=dict(size=5),
                hovertemplate=hover,
            ),
            go.Scatter(
                x=[t_selected],
                y=[value_selected],
                mode="markers",
                name="Selected step",
                marker=dict(size=12, color="crimson"),
                hovertemplate=hover,
            ),
        ]
    )
    fig.add_vline(x=t_selected, line=dict(color="crimson", width=1, dash="dot"))
    _apply_style(fig, uirevision="timeseries")
    fig.update_layout(
        showlegend=False,
        xaxis_title="Time step",
        yaxis_title=label,
        hovermode="closest",
    )
    return fig


def _apply_style(fig: go.Figure, uirevision: str) -> None:
    """Dashboard theme; uirevision keeps zoom and pan across redraws."""
    fig.update_layout(
        template="plotly_white",
        font=dict(family=FONT_FAMILY, size=12, color="#1f2328"),
        paper_bgcolor="white",
        margin=dict(t=8, b=8, l=8, r=8),
        uirevision=uirevision,
    )


def _bus_positions(bus_data: pd.DataFrame) -> pd.DataFrame:
    """Buses with x = longitude, y = latitude; buses without coordinates dropped."""
    missing = {"latitude", "longitude"} - set(bus_data.columns)
    if missing:
        raise ValueError(f"bus_data needs {sorted(missing)} to draw the feeder")
    buses = bus_data[["id", "name", "bus_type", "latitude", "longitude"]].dropna(
        subset=["latitude", "longitude"]
    )
    return buses.assign(
        id=buses["id"].astype(int), x=buses["longitude"], y=buses["latitude"]
    )


def _branch_positions(branch_data: pd.DataFrame, buses: pd.DataFrame) -> pd.DataFrame:
    """Branches with end coordinates x0, y0 (from bus) and x1, y1 (to bus)."""
    position = buses.set_index("id")[["x", "y"]]
    branches = branch_data[["fb", "tb", "type", "name", "status"]].astype(
        {"fb": int, "tb": int}
    )
    branches = branches.join(position.add_suffix("0"), on="fb", how="inner")
    return branches.join(position.add_suffix("1"), on="tb", how="inner")


def _segments(x0: pd.Series, x1: pd.Series) -> np.ndarray:
    """Interleave segment endpoints with NaN gaps: [x0, x1, nan, x0, x1, nan, ...]."""
    gaps = np.full(len(x0), np.nan)
    return np.column_stack([x0, x1, gaps]).ravel()


def _metric_color(value: float, cmin: float, cmax: float) -> str:
    """Color of value on COLORSCALE over [cmin, cmax]."""
    fraction = min(max((value - cmin) / (cmax - cmin), 0.0), 1.0)
    return sample_colorscale(COLORSCALE, [fraction])[0]


def _switch_traces(
    switches: pd.DataFrame, name: str, color: str, dash: str, symbol: str
) -> list[go.Scatter]:
    """One line trace for the switch spans and one marker trace at their midpoints."""
    line = go.Scatter(
        x=_segments(switches["x0"], switches["x1"]),
        y=_segments(switches["y0"], switches["y1"]),
        mode="lines",
        line=dict(color=color, width=3, dash=dash),
        name=name,
        legendgroup=name,
        showlegend=False,
        hoverinfo="skip",
    )
    markers = go.Scatter(
        x=(switches["x0"] + switches["x1"]) / 2,
        y=(switches["y0"] + switches["y1"]) / 2,
        mode="markers",
        name=name,
        legendgroup=name,
        text=[f"<b>{switch}</b><br>{name}" for switch in switches["name"]],
        hovertemplate="%{text}<extra></extra>",
        marker=dict(
            symbol=symbol, size=11, color=color, line=dict(color=color, width=2)
        ),
    )
    return [line, markers]
