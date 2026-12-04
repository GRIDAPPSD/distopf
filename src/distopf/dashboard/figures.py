"""Figures used by the Dash dashboard.

Pure functions: they take a case/result and return Plotly figures, so they can
be tested without running a Dash server.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from distopf.api import Case
from distopf.plot import plot_network
from distopf.results import PowerFlowResult

_PHASE_COLORS = {
    "a": "#1f77b4",
    "b": "#d62728",
    "c": "#2ca02c",
    "s1": "#9467bd",
    "s2": "#ff7f0e",
}
SELECTION_TRACE_INDEX = 0  # the selection ring is always the first trace
FONT_FAMILY = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"
ZERO_TOLERANCE = 1e-6  # p.u.; smaller values are solver noise, not data


def network_figure(
    case: Case,
    result: Optional[PowerFlowResult],
    t: Optional[int] = None,
    show_phases: str = "abc",
    show_reactive_power: bool = False,
    selected_xy: Optional[tuple[float, float]] = None,
    line_width: Optional[str] = None,
) -> go.Figure:
    """Network plot at time step ``t`` with a ring around the selected bus.

    The ring is the first trace (``SELECTION_TRACE_INDEX``) so callers can move
    it with a partial figure update instead of rebuilding the network.
    """
    if result is not None and t is None:
        # Pin a time step so plot_network does not build animation frames.
        t = first_time_step(result)
    fig = plot_network(
        case,
        result=result,
        show_phases=show_phases,
        show_reactive_power=show_reactive_power,
        t=t,
        line_width=line_width,
    )
    x, y = selected_xy if selected_xy is not None else (None, None)
    ring = go.Scatter(
        x=[x],
        y=[y],
        mode="markers",
        marker=dict(
            size=24, color="rgba(0,0,0,0)", line=dict(color="crimson", width=3)
        ),
        hoverinfo="skip",
        showlegend=False,
        name="Selected bus",
    )
    fig = go.Figure(data=[ring, *fig.data], layout=fig.layout)
    fig.update_layout(
        title=None,
        margin=dict(t=8, b=8, l=8, r=8),
        font=dict(family=FONT_FAMILY, size=12, color="#1f2328"),
        legend=dict(
            orientation="h",
            x=0,
            y=1,
            yanchor="bottom",
            bgcolor="rgba(255,255,255,0)",
            font=dict(size=11),
        ),
        dragmode="pan",
        uirevision=1,  # keep zoom and pan when the figure is redrawn
    )
    fig.update_traces(
        selector=dict(name="Buses"),
        marker_colorbar=dict(
            title=dict(text="V (p.u.)", side="right"),
            thickness=10,
            len=0.7,
            outlinewidth=0,
        ),
    )
    return fig


def dashboard_style(fig: go.Figure) -> go.Figure:
    """Apply the dashboard's light theme and font to a result figure."""
    fig.update_layout(
        template="plotly_white",
        font=dict(family=FONT_FAMILY, size=12, color="#1f2328"),
        paper_bgcolor="white",
    )
    return fig


def bus_positions(fig: go.Figure) -> dict[int, tuple[float, float]]:
    """Map bus id to its (x, y) position in a network figure."""
    nodes = next(trace for trace in fig.data if trace.name == "Buses")
    return {
        int(bus_id): (float(x), float(y))
        for bus_id, x, y in zip(nodes.customdata, nodes.x, nodes.y)
    }


def time_steps(result: Optional[PowerFlowResult]) -> list[int]:
    """Sorted time steps in the result's voltage table (empty if none)."""
    if result is None or result.voltages is None or "t" not in result.voltages:
        return []
    return sorted(int(t) for t in result.voltages["t"].unique())


def first_time_step(result: PowerFlowResult) -> Optional[int]:
    steps = time_steps(result)
    return steps[0] if steps else None


def _rows_for(df: Optional[pd.DataFrame], column: str, key: int) -> pd.DataFrame:
    """Rows of ``df`` where ``column == key``, ordered by time step."""
    if df is None or len(df) == 0 or column not in df.columns:
        return pd.DataFrame()
    rows = df.loc[df[column] == key]
    if "t" not in rows.columns:
        rows = rows.assign(t=0)
    return rows.sort_values("t")


def _first(df: pd.DataFrame, column: str, default):
    """First value of ``df[column]``, or ``default`` if there is none."""
    if column not in df.columns or len(df) == 0:
        return default
    return df[column].iloc[0]


def _phase_columns(df: pd.DataFrame) -> list[str]:
    """Phase columns with at least one value larger than ``ZERO_TOLERANCE``."""
    return [
        ph
        for ph in _PHASE_COLORS
        if ph in df.columns and (df[ph].abs() > ZERO_TOLERANCE).any()
    ]


# Comparison styling: color identifies the run, dash style the phase.
RUN_COLORS = ["#1f5fa8", "#d62728", "#2ca02c", "#9467bd"]
_PHASE_DASHES = {"a": "solid", "b": "dash", "c": "dot", "s1": "solid", "s2": "dash"}


def _bus_sections(
    result: PowerFlowResult, bus_id: int
) -> list[tuple[str, pd.DataFrame]]:
    """``(key, rows)`` for each per-phase quantity the result has at the bus."""
    return [
        ("voltage", _rows_for(result.voltages, "id", bus_id)),
        ("p_flow", _rows_for(result.active_power_flows, "tb", bus_id)),
        ("q_flow", _rows_for(result.reactive_power_flows, "tb", bus_id)),
        ("p_load", _rows_for(result.active_power_loads, "id", bus_id)),
        ("q_load", _rows_for(result.reactive_power_loads, "id", bus_id)),
        ("p_gen", _rows_for(result.active_power_generation, "id", bus_id)),
        ("q_gen", _rows_for(result.reactive_power_generation, "id", bus_id)),
        ("p_bat", _rows_for(result.battery_active_power, "id", bus_id)),
        ("q_cap", _rows_for(result.capacitor_reactive_power, "id", bus_id)),
    ]


def bus_detail_figure(
    runs: PowerFlowResult | dict[str, PowerFlowResult],
    bus_id: int,
    t: Optional[int] = None,
) -> go.Figure:
    """Time series of every result quantity at one bus.

    One row per quantity with data at the bus: voltage, power flowing into the
    bus from its parent branch, load, generation, battery, capacitor and SOC.
    Pass one result, or ``{label: result}`` to overlay runs (color = run,
    dash = phase). A dotted vertical line marks time step ``t`` when given.
    """
    if isinstance(runs, PowerFlowResult):
        runs = {"": runs}
    comparing = len(runs) > 1
    first = next(iter(runs.values()))
    from_name = _first(
        _rows_for(first.active_power_flows, "tb", bus_id), "from_name", "parent"
    )
    titles = {
        "voltage": "Voltage (p.u.)",
        "p_flow": f"P flow from {from_name} (p.u.)",
        "q_flow": f"Q flow from {from_name} (p.u.)",
        "p_load": "Load P (p.u.)",
        "q_load": "Load Q (p.u.)",
        "p_gen": "Generator P (p.u.)",
        "q_gen": "Generator Q (p.u.)",
        "p_bat": "Battery P (p.u.)",
        "q_cap": "Capacitor Q (p.u.)",
        "soc": "Battery SOC (%)",
    }
    data = {
        label: dict(_bus_sections(result, bus_id)) for label, result in runs.items()
    }
    socs = {
        label: _rows_for(result.soc, "id", bus_id) for label, result in runs.items()
    }

    def has_data(key: str) -> bool:
        if key == "soc":
            return any(len(df) > 0 for df in socs.values())
        return any(_phase_columns(sections[key]) for sections in data.values())

    keys = [key for key in titles if has_data(key)]
    if not keys:
        fig = go.Figure()
        fig.add_annotation(text="No results at this bus", showarrow=False)
        fig.update_layout(xaxis_visible=False, yaxis_visible=False)
        return fig

    n_rows = len(keys)
    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.25 / n_rows,
        subplot_titles=[titles[key] for key in keys],
    )
    shown_in_legend = set()
    for i, label in enumerate(runs):
        run_color = RUN_COLORS[i % len(RUN_COLORS)]
        for row, key in enumerate(keys, start=1):
            if key == "soc":
                soc = socs[label]
                if len(soc) == 0:
                    continue
                legend_key = (label, "soc")
                fig.add_trace(
                    go.Scatter(
                        x=soc["t"],
                        y=soc["value"] * 100,
                        mode="lines+markers",
                        name="SOC",
                        legendgroup=label or "soc",
                        legendgrouptitle_text=label or None,
                        showlegend=legend_key not in shown_in_legend,
                        line=dict(color=run_color if comparing else "black"),
                    ),
                    row=row,
                    col=1,
                )
                shown_in_legend.add(legend_key)
                continue
            df = data[label][key]
            for ph in _phase_columns(df):
                legend_key = (label, ph)
                if comparing:
                    line = dict(color=run_color, dash=_PHASE_DASHES[ph])
                else:
                    line = dict(color=_PHASE_COLORS[ph])
                fig.add_trace(
                    go.Scatter(
                        x=df["t"],
                        y=df[ph],
                        mode="lines+markers",
                        name=f"Phase {ph.upper()}",
                        legendgroup=label or ph,
                        legendgrouptitle_text=label or None,
                        showlegend=legend_key not in shown_in_legend,
                        line=line,
                    ),
                    row=row,
                    col=1,
                )
                shown_in_legend.add(legend_key)

    name = _first(_rows_for(first.voltages, "id", bus_id), "name", bus_id)
    fig.update_xaxes(title_text="Time step", row=n_rows, col=1)
    if t is not None and len(time_steps(first)) > 1:
        fig.add_vline(x=t, line_dash="dot", line_color="gray")
    fig.update_layout(
        title=f"Bus {name}" + (" — runs compared" if comparing else ""),
        height=max(400, 180 * n_rows),
        margin=dict(t=60, b=40, l=60, r=20),
    )
    return fig
