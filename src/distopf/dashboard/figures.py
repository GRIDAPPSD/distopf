"""Figures used by the Dash dashboard.

Pure functions: they take a case/result and return Plotly figures, so they can
be tested without running a Dash server.
"""

from __future__ import annotations

from typing import Optional

import plotly.graph_objects as go

from distopf.api import Case
from distopf.plot import plot_network
from distopf.results import PowerFlowResult

SELECTION_TRACE_NAME = "Selected bus"  # the ring is the last trace, so drawn on top
FONT_FAMILY = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"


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

    The ring is the last trace, so it is drawn above every other layer. Find it
    with ``selection_trace_index`` to move it with a partial figure update
    instead of rebuilding the network.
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
        name=SELECTION_TRACE_NAME,
    )
    fig = go.Figure(data=[*fig.data, ring], layout=fig.layout)
    fig.update_layout(
        title=None,  # the dashboard explains colors and widths in its toolbar
        margin=dict(t=8, b=8, l=8, r=8),
        uirevision=1,  # keep zoom and pan when the figure is redrawn
    )
    return fig


def selection_trace_index(fig: go.Figure) -> int:
    """Index of the selected-bus ring in a ``network_figure``."""
    return next(
        i for i, trace in enumerate(fig.data) if trace.name == SELECTION_TRACE_NAME
    )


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
