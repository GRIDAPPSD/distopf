"""
plot.py - Plotly visualization functions for LinDistModel results
"""

from typing import Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from distopf.matrix_models.base import LinDistBase
from distopf.api import Case
from distopf.results import PHASE_COLUMNS, SOURCE_BUS_TYPES, PowerFlowResult
from distopf.utils.input_handlers import legacy_device_case


def _get_id_name_cols(df: pd.DataFrame) -> tuple[str, str]:
    """Return the (id_col, name_col) pair present in df.

    Supports both bus-indexed DataFrames (id, name) and
    branch-indexed DataFrames (tb, to_name).
    """
    if "tb" in df.columns:
        return "tb", "to_name" if "to_name" in df.columns else "tb"
    return "id", "name"


def _choose_t(df, t=None):
    df = df.copy()
    if "t" in df.columns:
        if t is None and len(df) > 0:
            t = min(df.t)
        df = df.loc[df.t == t, :]
        df = df.drop("t", axis=1)
    return df


def _remove_empty_triplex_phases(df: pd.DataFrame) -> pd.DataFrame:
    """Remove s1 and s2 columns if they contain only NaNs or 0s.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to clean

    Returns
    -------
    pd.DataFrame
        DataFrame with empty triplex columns removed
    """
    df = df.copy()
    for col in ["s1", "s2"]:
        if col in df.columns:
            col_data = df[col].dropna()
            if len(col_data) == 0 or (col_data == 0).all():
                df = df.drop(columns=[col])
    return df


def _category_x(fig: go.Figure) -> go.Figure:
    """Treat bar x values (bus names) as categories.

    Numeric names would otherwise put bars on a continuous axis where each is
    one unit wide and nearly invisible.
    """
    fig.update_xaxes(type="category")
    return fig


def _label_distance_axis(fig: go.Figure, n_panels: int) -> None:
    """One x-axis title under the middle phase panel instead of one per panel."""
    fig.update_xaxes(title_text="Hops from source", row=1, col=(n_panels + 1) // 2)


_CLOCK_EPOCH = pd.Timestamp("2000-01-01")  # midnight of "day 1" for clock axes


def clock_times(steps, delta_t: Optional[float]):
    """Time-step numbers as clock times (``delta_t`` hours per step, from midnight).

    Without ``delta_t`` the step numbers are returned unchanged, so plots fall
    back to a step axis.
    """
    if delta_t is None:
        return steps
    hours = np.asarray(steps, dtype=float) * delta_t
    return _CLOCK_EPOCH + pd.to_timedelta(hours, unit="h")


def _label_time_axis(fig: go.Figure, delta_t: Optional[float], **rows) -> None:
    """Title the time axis; clock times show as ``HH:MM`` (``Day d HH:MM`` past 24 h).

    ``rows`` (e.g. ``row=2, col=1``) selects the x-axes, as for ``update_xaxes``.
    """
    if delta_t is None:
        fig.update_xaxes(title_text="Time step", **rows)
        return
    times = pd.to_datetime(
        [x for trace in fig.data if trace.x is not None for x in trace.x]
    )
    span_days = (times.max() - times.min()).total_seconds() / 86400 if len(times) else 0
    tick_format = "%H:%M" if span_days < 1 else "Day %-d %H:%M"
    fig.update_xaxes(
        title_text="Time of day" if span_days < 1 else "Time",
        type="date",
        tickformat=tick_format,
        **rows,
    )


def _case_delta_t(result: PowerFlowResult) -> Optional[float]:
    """Hours per step of the result's case, None when the case is unknown."""
    return result.case.delta_t if result.case is not None else None


def plot_schedules(
    schedules: pd.DataFrame, delta_t: Optional[float] = None
) -> go.Figure:
    """
    Plot time-series schedules as faceted line plots.

    Each column (except 'time') is plotted as a separate facet row with
    its own independent y-axis scale. Variables are differentiated by color
    with y-axis titles showing the variable name.

    Parameters
    ----------
    schedules : pd.DataFrame
        DataFrame with a 'time' column and arbitrary number of schedule columns
    delta_t : float, optional
        Hours per time step. When given, the x-axis shows clock time.

    Returns
    -------
    fig : Plotly figure object
        Faceted line plot with one row per schedule variable
    """
    df = schedules.copy()
    df["time"] = clock_times(df["time"], delta_t)
    variables = [col for col in df.columns if col != "time"]

    df_melted = df.melt(id_vars="time")

    # Plotly requires spacing < 1 / (rows - 1); shrink it and grow the figure
    # so cases with many schedule columns still get readable rows.
    n_rows = len(variables)
    row_spacing = min(0.03, 0.3 / max(n_rows - 1, 1))
    fig = px.line(
        df_melted,
        x="time",
        y="value",
        facet_row="variable",
        color="variable",
        facet_row_spacing=row_spacing,
        height=max(450, 110 * n_rows),
    )

    # Hide legend and remove facet annotations
    fig.update_layout(showlegend=False)
    fig.for_each_annotation(lambda a: a.update(text=""))

    # Make y-axes independent and set titles
    # Reverse the order to match facet row ordering
    for i, variable in enumerate(reversed(variables), 1):
        fig.update_yaxes(title_text=variable, matches=None, row=i, col=1)
    _label_time_axis(fig, delta_t, row=1, col=1)

    return fig


def plot_voltages(v: pd.DataFrame, t=None) -> go.Figure:
    """
    Parameters
    ----------
    v : pd.DataFrame, Dataframe containing solved voltages for each bus.
        Typically generated by the LinDistModel.get_voltages() method.
    t : int or None
        Time step to plot. If None and v contains multiple time steps,
        creates an animated figure with a slider.

    Returns
    -------
    fig : Plotly figure object
        Plotly figure object containing the voltage magnitudes for each bus.
        If multiple time steps are present and t is None, returns an animated figure.
    """
    v = _remove_empty_triplex_phases(v)

    v = v.copy()
    if "id" not in v.columns:
        v["id"] = v.index
    if "name" not in v.columns:
        v["name"] = v["id"]

    # Check if we should create animation
    animate = t is None and "t" in v.columns and len(v.t.unique()) > 1

    if not animate:
        v = _choose_t(v, t=t)
        v = v.melt(
            ignore_index=False, id_vars=["id", "name"], var_name="phase", value_name="v"
        )
        v["v"] = v["v"].astype(float)
        fig = px.scatter(v, x=v.name, y="v", facet_col="phase", color="phase")
    else:
        v = v.melt(
            ignore_index=False,
            id_vars=["id", "name", "t"],
            var_name="phase",
            value_name="v",
        )
        v["v"] = v["v"].astype(float)
        fig = px.scatter(
            v, x=v.name, y="v", facet_col="phase", color="phase", animation_frame="t"
        )

    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1].upper()))
    fig.for_each_xaxis(lambda a: a.update(title="Bus Name"))
    return fig


def compare_voltages(v1: pd.DataFrame, v2: pd.DataFrame, t=None) -> go.Figure:
    """
    Visually compare voltages by plotting two different results.
    Parameters
    ----------
    v1 : pd.DataFrame
    v2 : pd.DataFrame

    Returns
    -------
    fig : Plotly figure object
    """
    v1 = _remove_empty_triplex_phases(v1)
    v2 = _remove_empty_triplex_phases(v2)
    v1 = v1.copy()
    v2 = v2.copy()

    for df in (v1, v2):
        if "id" not in df.columns:
            df["id"] = df.index
        if "name" not in df.columns:
            df["name"] = df["id"]

    has_t1 = "t" in v1.columns
    has_t2 = "t" in v2.columns

    # If user passed a specific t, filter to that single timestep
    if t is not None:
        if has_t1:
            v1 = v1.loc[v1.t == t, :]
        if has_t2:
            v2 = v2.loc[v2.t == t, :]

    id_vars1 = ["id", "name"] + (["t"] if "t" in v1.columns else [])
    id_vars2 = ["id", "name"] + (["t"] if "t" in v2.columns else [])

    v1m = v1.melt(
        ignore_index=True, var_name="phase", id_vars=id_vars1, value_name="v1"
    )
    v2m = v2.melt(
        ignore_index=True, var_name="phase", id_vars=id_vars2, value_name="v2"
    )

    merge_keys = ["id", "name", "phase"]
    if "t" in v1m.columns and "t" in v2m.columns:
        merge_keys.append("t")

    v = pd.merge(v1m, v2m, on=merge_keys)

    long_id_vars = ["id", "name", "phase"] + (["t"] if "t" in v.columns else [])
    v = v.melt(
        ignore_index=True,
        var_name="value",
        id_vars=long_id_vars,
        value_name="v",
    ).sort_values(by=long_id_vars)

    # Build figure - use animation_frame if we have a time column
    if "t" in v.columns and v["t"].nunique() > 1:
        v = v.sort_values(by=["t", "id", "phase"])
        fig = px.line(
            v,
            x="name",
            facet_col="phase",
            y="v",
            color="value",
            markers=True,
            animation_frame="t",
        )
        # Fix y-axis range so it doesn't jump between frames
        ymin, ymax = v["v"].min(), v["v"].max()
        pad = (ymax - ymin) * 0.05 if ymax > ymin else 1
        fig.update_yaxes(range=[ymin - pad, ymax + pad])
    else:
        fig = px.line(
            v,
            x="name",
            facet_col="phase",
            y="v",
            color="value",
            markers=True,
        )

    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1].upper()))
    fig.for_each_xaxis(lambda a: a.update(title="Bus Name"))
    return fig


def voltage_differences(v1: pd.DataFrame, v2: pd.DataFrame, t=None) -> go.Figure:
    """
    Visually compare voltages from two different results by plotting the difference v1-v2.
    Parameters
    ----------
    v1 : pd.DataFrame
    v2 : pd.DataFrame

    Returns
    -------
    fig : Plotly figure object
    """
    v1 = _remove_empty_triplex_phases(v1)
    v2 = _remove_empty_triplex_phases(v2)
    v1 = v1.copy()
    v2 = v2.copy()
    if "id" not in v1.columns:
        v1["id"] = v1.index
    if "name" not in v1.columns:
        v1["name"] = v1["id"]
    if "id" not in v2.columns:
        v2["id"] = v2.index
    if "name" not in v2.columns:
        v2["name"] = v2["id"]
    if "t" in v1.columns:
        if t is None:
            t1 = min(v1.t)
        v1 = pd.DataFrame(v1.loc[v1.t == t1, :])
        v1 = v1.drop("t", axis=1)
    if "t" in v2.columns:
        if t is None:
            t2 = min(v2.t)
        v2 = pd.DataFrame(v2.loc[v2.t == t2, :])
        v2 = v2.drop("t", axis=1)
    v1 = v1.melt(
        ignore_index=True, var_name="phase", id_vars=["id", "name"], value_name="v1"
    )
    v2 = v2.melt(
        ignore_index=True, var_name="phase", id_vars=["id", "name"], value_name="v2"
    )
    v = pd.merge(v1, v2, on=["id", "name", "phase"])
    v["diff"] = v["v1"] - v["v2"]
    # fig = px.line(v, x="id", y="diff", facet_col="phase")
    fig = px.bar(
        v,
        x="name",
        y="diff",
        color="phase",
        barmode="group",
    )
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1].upper()))
    fig.for_each_xaxis(lambda a: a.update(title="Bus Name"))
    return _category_x(fig)


def plot_power_flows(
    p: pd.DataFrame,
    q: pd.DataFrame,
    t: int = None,
) -> go.Figure:
    """
    Plot the active and reactive power flowing into each bus on each phase.

    Parameters
    ----------
    p : pd.DataFrame
        Active power flows with columns ``fb``, ``tb``, ``from_name``,
        ``to_name``, optionally ``t``, and phase columns ``a``, ``b``, ``c``
        (and optionally ``s1``, ``s2`` for triplex lines) containing real floats.
    q : pd.DataFrame
        Reactive power flows with the same structure as ``p``.
    t : int or None
        Time step to plot. If None and flows contain multiple time steps,
        creates an animated figure with a slider.

    Returns
    -------
    fig : Plotly figure object
    """
    p = _remove_empty_triplex_phases(p)
    q = _remove_empty_triplex_phases(q)

    # Check if we should create animation
    animate = t is None and "t" in p.columns and len(p.t.unique()) > 1

    if not animate:
        p = _choose_t(p, t)
        q = _choose_t(q, t)

    id_vars = ["fb", "tb", "from_name", "to_name"]
    phase_cols = [c for c in PHASE_COLUMNS if c in p.columns]

    animation_frame = None
    if animate:
        id_vars = ["fb", "tb", "from_name", "to_name", "t"]
        animation_frame = "t"

    p_long = p[id_vars + phase_cols].melt(
        id_vars=id_vars, var_name="phase", value_name="power"
    )
    p_long["part"] = "p"

    q_long = q[id_vars + phase_cols].melt(
        id_vars=id_vars, var_name="phase", value_name="power"
    )
    q_long["part"] = "q"

    df = pd.concat([p_long, q_long], ignore_index=True)

    fig = px.bar(
        df,
        x="to_name",
        y="power",
        facet_col="phase",
        facet_row="part",
        color="phase",
        category_orders={"phase": phase_cols, "part": ["q", "p"]},
        labels={"to_name": "To-Bus Name"},
        animation_frame=animation_frame,
    )
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1].upper()))

    # In plotly, facet_row places the first category on the BOTTOM row.
    # With category_orders={"part": ["q", "p"]}, bottom row = q, top row = p.
    # yaxis1..N correspond to the bottom row (q); yaxis(N+1)..2N to top row (p).
    n_phases = len(phase_cols)
    p_first_axis = n_phases + 1  # first p-row yaxis index
    layout_updates = {
        "yaxis_title": "Reactive Power (p.u.)",
        f"yaxis{p_first_axis}_title": "Active Power (p.u.)",
    }
    fig.update_layout(**layout_updates)
    return _category_x(fig)


# def plot_power_flows(s: pd.DataFrame, t=None) -> go.Figure:
#     """
#     Plot the active and reactive power flowing into each bus on each phase.
#     Parameters
#     ----------
#     s : pd.DataFrame
#     t : int or None
#         Time step to plot. Defaults to 0 when a ``t`` column is present.

#     Returns
#     -------
#     fig : Plotly figure object
#     """
#     s = _choose_t(s, t)
#     s = s.melt(
#         ignore_index=True,
#         id_vars=["fb", "tb", "from_name", "to_name"],
#         var_name="phase",
#         value_name="s",
#     )
#     s["p"] = s.s.apply(lambda x: x.real)
#     s["q"] = s.s.apply(lambda x: x.imag)
#     del s["s"]
#     s = s.melt(
#         ignore_index=True,
#         id_vars=["fb", "tb", "from_name", "to_name", "phase"],
#         var_name="part",
#         value_name="power",
#     )
#     fig = px.bar(
#         s,
#         x="to_name",
#         y="power",
#         facet_col="phase",
#         facet_row="part",
#         color="phase",
#         labels={"to_name": "To-Bus Name"},
#     )
#     fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1].upper()))
#     fig.update_layout(
#         yaxis4_title="Active Power (p.u.)",
#         yaxis_title="Reactive Power (p.u.)",
#     )
#     return fig


def plot_gens(p_gens: pd.DataFrame, q_gens: pd.DataFrame, t=None) -> go.Figure:
    """
    Plot the active and reactive power flowing into each bus on each phase.
    Parameters
    ----------
    p_gens : pd.DataFrame
    q_gens : pd.DataFrame
    t : int or None
        Time step to plot. If None and gens contain multiple time steps,
        creates an animated figure with a slider.
    Returns
    -------
    fig : Plotly figure object
    """
    p_gens = _remove_empty_triplex_phases(p_gens)
    q_gens = _remove_empty_triplex_phases(q_gens)

    p_gens = p_gens.copy()
    q_gens = q_gens.copy()

    # Check if we should create animation
    animate = t is None and "t" in p_gens.columns and len(p_gens.t.unique()) > 1

    if not animate:
        p_gens = _choose_t(p_gens, t=t)
        q_gens = _choose_t(q_gens, t=t)

    animation_frame = None
    id_vars_p = ["id", "name"]
    id_vars_gens = ["id", "name", "phase"]
    if animate:
        id_vars_p = ["id", "name", "t"]
        id_vars_gens = ["id", "name", "phase", "t"]
        animation_frame = "t"

    p_gens = p_gens.melt(
        ignore_index=True,
        id_vars=id_vars_p,
        var_name="phase",
        value_name="P",
    )
    q_gens = q_gens.melt(
        ignore_index=True,
        id_vars=id_vars_p,
        var_name="phase",
        value_name="Q",
    )
    gens = pd.merge(
        p_gens,
        q_gens,
        how="outer",
        on=["id", "name", "phase"] + (["t"] if animate else []),
    )
    gens.id = p_gens.id
    gens.name = p_gens.name
    gens.phase = p_gens.phase
    if animate:
        gens["t"] = p_gens["t"]
    gens["P"] = p_gens["P"]
    gens["Q"] = q_gens["Q"]
    gens = gens.melt(
        ignore_index=False,
        id_vars=id_vars_gens,
        var_name="part",
        value_name="power",
    )
    fig = px.bar(
        gens,
        x="name",
        y="power",
        facet_col="phase",
        facet_row="part",
        color="phase",
        labels={"name": "Bus Name"},
        animation_frame=animation_frame,
    )
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1].upper()))
    fig.update_yaxes(title_text="Active Power (p.u.)", row=2, col=1)
    fig.update_yaxes(title_text="Reactive Power (p.u.)", row=1, col=1)
    return _category_x(fig)


def plot_pq(p: pd.DataFrame, q: pd.DataFrame, t=None) -> go.Figure:
    """
    Plot the active and reactive power.
    Parameters
    ----------
    p : pd.DataFrame
    q : pd.DataFrame
    t : int or None
        Time step to plot. If None and power contain multiple time steps,
        creates an animated figure with a slider.
    Returns
    -------
    fig : Plotly figure object
    """
    p = _remove_empty_triplex_phases(p)
    q = _remove_empty_triplex_phases(q)

    p = p.copy()
    q = q.copy()

    # Check if we should create animation
    animate = t is None and "t" in p.columns and len(p.t.unique()) > 1

    if not animate:
        if t is None:
            t = 0
        if "t" in p.columns:
            t1 = t
            if t is None and len(p) > 0:
                t1 = min(p.t)
            p = pd.DataFrame(p.loc[p.t == t1, :])
            p = p.drop("t", axis=1)
        if "t" in q.columns:
            t2 = t
            if t is None and len(q) > 0:
                t2 = min(q.t)
            q = pd.DataFrame(q.loc[q.t == t2, :])
            q = q.drop("t", axis=1)

    id_col, name_col = _get_id_name_cols(p)
    time_cols = ["t"] if animate else []  # animation frames need the t column
    phase_cols = [c for c in ("a", "b", "c") if c in p.columns]
    p = p[[id_col, name_col] + time_cols + phase_cols]
    q = q[[id_col, name_col] + time_cols + [c for c in phase_cols if c in q.columns]]

    animation_frame = None
    id_vars = [id_col, name_col]
    id_vars_final = [id_col, name_col, "phase"]
    if animate:
        id_vars = [id_col, name_col, "t"]
        id_vars_final = [id_col, name_col, "phase", "t"]
        animation_frame = "t"

    p = p.melt(
        ignore_index=True,
        id_vars=id_vars,
        var_name="phase",
        value_name="P",
    )
    q = q.melt(
        ignore_index=True,
        id_vars=id_vars,
        var_name="phase",
        value_name="Q",
    )
    merge_cols = [id_col, name_col, "phase"] + (["t"] if animate else [])
    pq = pd.merge(p, q, how="outer", on=merge_cols)
    pq[id_col] = p[id_col]
    pq[name_col] = p[name_col]
    pq.phase = p.phase
    if animate:
        pq["t"] = p["t"]
    pq["P"] = p["P"]
    pq["Q"] = q["Q"]
    pq = pq.melt(
        ignore_index=False,
        id_vars=id_vars_final,
        var_name="part",
        value_name="power",
    )
    fig = px.bar(
        pq,
        x=name_col,
        y="power",
        facet_col="phase",
        facet_row="part",
        color="phase",
        labels={name_col: "Bus Name"},
        animation_frame=animation_frame,
    )
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1].upper()))
    fig.update_layout(
        yaxis4_title="Active Power (p.u.)",
        yaxis_title="Reactive Power (p.u.)",
    )
    return _category_x(fig)


def compare_flows(s1: pd.DataFrame, s2: pd.DataFrame, t=None) -> go.Figure:
    """
    Similar to plot_power_flows but plots two results side by side.
    Parameters
    ----------
    s1 : pd.DataFrame
    s2 : pd.DataFrame

    Returns
    -------
    fig : Plotly figure object
    """
    s1 = _remove_empty_triplex_phases(s1)
    s2 = _remove_empty_triplex_phases(s2)
    s1 = s1.copy()
    s2 = s2.copy()
    if "from_name" not in s1.columns:
        s1["from_name"] = s1.fb
    if "to_name" not in s1.columns:
        s1["to_name"] = s1.tb
    if "from_name" not in s2.columns:
        s2["from_name"] = s2.fb
    if "to_name" not in s2.columns:
        s2["to_name"] = s2.tb

    has_t1 = "t" in s1.columns
    has_t2 = "t" in s2.columns

    # If user passed a specific t, filter to that single timestep
    if t is not None:
        if has_t1:
            s1 = s1.loc[s1.t == t, :]
        if has_t2:
            s2 = s2.loc[s2.t == t, :]

    id_vars1 = ["fb", "tb", "from_name", "to_name"] + (
        ["t"] if "t" in s1.columns else []
    )
    id_vars2 = ["fb", "tb", "from_name", "to_name"] + (
        ["t"] if "t" in s2.columns else []
    )
    s1 = s1.melt(ignore_index=True, var_name="phase", id_vars=id_vars1, value_name="s")
    s1["p"] = s1.s.apply(np.real)
    s1["q"] = s1.s.apply(np.imag)
    del s1["s"]
    id_vars1 = id_vars1 + ["phase"]
    s1 = s1.melt(ignore_index=True, var_name="part", id_vars=id_vars1, value_name="s1")

    s2 = s2.melt(ignore_index=True, var_name="phase", id_vars=id_vars2, value_name="s")
    s2["p"] = s2.s.apply(np.real)
    s2["q"] = s2.s.apply(np.imag)
    del s2["s"]
    id_vars2 = id_vars2 + ["phase"]
    s2 = s2.melt(ignore_index=True, var_name="part", id_vars=id_vars2, value_name="s2")

    merge_keys = ["fb", "tb", "from_name", "to_name", "phase", "part"]
    if "t" in s1.columns and "t" in s2.columns:
        merge_keys.append("t")

    s = pd.merge(s1, s2, on=merge_keys, how="outer")

    s = s.melt(
        ignore_index=True, var_name="value", id_vars=merge_keys, value_name="power"
    ).sort_values(by=["t", "tb", "phase", "part"])
    # Build figure - use animation_frame if we have a time column
    if "t" in s.columns and s["t"].nunique() > 1:
        s = s.sort_values(by=["t", "tb", "phase", "part"])
        fig = px.bar(
            s,
            x="to_name",
            y="power",
            color="value",
            facet_col="phase",
            facet_row="part",
            barmode="group",
            labels={"to_name": "To-Bus Name"},
            animation_frame="t",
        )
        ymin, ymax = s["power"].min(), s["power"].max()
        pad = (ymax - ymin) * 0.05 if ymax > ymin else 1
        fig.update_yaxes(range=[ymin - pad, ymax + pad])
    else:
        fig = px.bar(
            s,
            x="to_name",
            y="power",
            color="value",
            facet_col="phase",
            facet_row="part",
            barmode="group",
            labels={"to_name": "To-Bus Name"},
        )
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1].upper()))
    fig.update_layout(
        yaxis4_title="Active Power (p.u.)",
        yaxis_title="Reactive Power (p.u.)",
    )
    return _category_x(fig)


def plot_ders(ders: pd.DataFrame) -> go.Figure:
    """
    Plot the generated power for each DER.
    Parameters
    ----------
    ders : pd.DataFrame

    Returns
    -------
    fig : Plotly figure object
    """
    ders = ders.copy()
    dec_var = ders.melt(
        ignore_index=False,
        var_name="phase",
        value_name="Generated Power (p.u.)",
        id_vars=["id", "name"],
    )
    fig = px.bar(
        dec_var,
        x=dec_var.name,
        y="Generated Power (p.u.)",
        color="phase",
        barmode="group",
        labels={"name": "DER Bus Name"},
    )
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]).upper())
    return _category_x(fig)


def plot_polar(p: pd.DataFrame, q: pd.DataFrame, t=None) -> go.Figure:
    p = _remove_empty_triplex_phases(p)
    q = _remove_empty_triplex_phases(q)

    p = p.copy()
    q = q.copy()

    # Check if we should create animation
    animate = t is None and "t" in p.columns and len(p.t.unique()) > 1

    if not animate:
        if t is None:
            t = 0
        if "t" in p.columns:
            t1 = t
            if t is None and len(p) > 0:
                t1 = min(p.t)
            p = pd.DataFrame(p.loc[p.t == t1, :])
            p = p.drop("t", axis=1)
        if "t" in q.columns:
            t2 = t
            if t is None and len(q) > 0:
                t2 = min(q.t)
            q = pd.DataFrame(q.loc[q.t == t2, :])
            q = q.drop("t", axis=1)

    id_col, name_col = _get_id_name_cols(p)
    time_cols = ["t"] if animate else []  # animation frames need the t column
    phase_cols = [c for c in ("a", "b", "c") if c in p.columns]
    p = p[[id_col, name_col] + time_cols + phase_cols]
    q = q[[id_col, name_col] + time_cols + [c for c in phase_cols if c in q.columns]]

    animation_frame = None
    id_vars = [id_col, name_col]
    merge_cols = [id_col, name_col, "phase"]
    if animate:
        id_vars = [id_col, name_col, "t"]
        merge_cols = [id_col, name_col, "phase", "t"]
        animation_frame = "t"

    p = p.melt(
        ignore_index=True,
        id_vars=id_vars,
        var_name="phase",
        value_name="value",
    )
    q = q.melt(
        ignore_index=True,
        id_vars=id_vars,
        var_name="phase",
        value_name="value",
    )
    pq = pd.merge(p, q, how="outer", on=merge_cols)
    pq[id_col] = p[id_col]
    pq[name_col] = p[name_col]
    pq.phase = p.phase
    if animate:
        pq["t"] = p["t"]
    pq["p"] = p.value
    pq["q"] = q.value
    pq["s"] = pq.p.astype(float) + 1j * pq.q.astype(float)
    pq["r"] = np.abs(pq.s)
    pq["th"] = np.angle(pq.s, deg=True)
    fig = px.scatter_polar(
        pq,
        r="r",
        theta="th",
        color="phase",
        # range_theta=[-90, 90],
        start_angle=0,
        direction="counterclockwise",
        hover_data=name_col,
        animation_frame=animation_frame,
    )
    return fig


def plot_batteries(
    p: pd.DataFrame, soc: pd.DataFrame, delta_t: Optional[float] = None
) -> go.Figure:
    df = p.copy()
    p_last = df.loc[df.t == df.t.max(), :].copy()
    p_last.loc[:, "t"] = df.t.max() + 1
    df = pd.concat([df, p_last]).reset_index(drop=True)
    soc = soc.copy()
    soc.t = soc.t + 1
    soc.value = soc.value * 100
    df["value"] = df.a + df.b + df.c
    df["variable"] = "power"
    df.drop(["a", "b", "c"], axis=1)
    soc["variable"] = "soc"
    df = pd.concat([df, soc])
    df["time"] = clock_times(df["t"], delta_t)
    fig = px.line(
        df,
        x="time",
        y="value",
        facet_row="variable",
        color="name",
        labels={"name": "Battery"},
    )
    for trace in fig.data:
        if trace.yaxis == "y2":  # Top row uses y2 axis
            trace.update(line_shape="hv")
    panel_titles = {
        "power": "Battery Active Power (discharging +)",
        "soc": "Battery SOC",
    }
    fig.for_each_annotation(
        lambda a: a.update(text=panel_titles.get(a.text.split("=")[-1], ""))
    )
    fig.update_layout(
        yaxis2_title="Active power (p.u.)",
        yaxis_title="State of charge (%)",
        yaxis=dict(matches=None),  # Make bottom y-axis independent
        yaxis2=dict(matches=None),  # Make top y-axis independent
    )
    _label_time_axis(fig, delta_t)
    fig.update_xaxes(title_text=None, row=2, col=1)  # only the bottom panel is titled

    return fig


def _regulator_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per (regulator, phase, t): ``frame``'s a/b/c columns stacked."""
    phases = [ph for ph in ("a", "b", "c") if ph in frame.columns]
    stacked = frame.melt(
        id_vars=["from_name", "to_name", "t"],
        value_vars=phases,
        var_name="phase",
        value_name="value",
    ).dropna(subset=["value"])
    stacked["regulator"] = (
        stacked.from_name.astype(str) + "→" + stacked.to_name.astype(str)
    )
    return stacked.set_index(["regulator", "phase", "t"])


def plot_regulator_taps(
    reg_taps: pd.DataFrame,
    tap_ratios: Optional[pd.DataFrame] = None,
    delta_t: Optional[float] = None,
) -> go.Figure:
    """Heatmap of regulator tap positions: one row per regulator phase, one column
    per time step. Red is a boosting tap (positive), blue a bucking tap; hover
    shows the voltage ratio when ``tap_ratios`` is given."""
    taps = _regulator_rows(reg_taps)["value"].unstack("t")
    rows = [f"{regulator} · {phase}" for regulator, phase in taps.index]
    steps = taps.columns
    if delta_t is None:
        columns = [str(step) for step in steps]
    else:
        columns = list(pd.Series(clock_times(steps, delta_t)).dt.strftime("%H:%M"))
    ratios = None
    if tap_ratios is not None:
        ratios = _regulator_rows(tap_ratios)["value"].unstack("t").reindex(taps.index)
    limit = max(float(np.abs(taps.to_numpy()).max()), 1.0)
    fig = go.Figure(
        go.Heatmap(
            z=taps.to_numpy(),
            x=columns,
            y=rows,
            customdata=None if ratios is None else ratios.to_numpy(),
            text=taps.to_numpy().round().astype(int).astype(str),
            texttemplate="%{text}",
            hovertemplate="%{y}<br>%{x}<br>Tap %{z:+.0f}"
            + ("" if ratios is None else "<br>Ratio %{customdata:.4f}")
            + "<extra></extra>",
            colorscale="RdBu_r",
            zmin=-limit,
            zmax=limit,
            colorbar=dict(title="Tap"),
        )
    )
    fig.update_layout(
        title="Regulator tap positions",
        xaxis=dict(
            type="category", title="Time step" if delta_t is None else "Time of day"
        ),
        yaxis=dict(autorange="reversed", type="category"),
    )
    return fig


# Comparison styling: color identifies the run, dash style the phase.
RUN_COLORS = ["#1f5fa8", "#d62728", "#2ca02c", "#9467bd"]
_PHASE_COLORS = {
    "a": "#1f77b4",
    "b": "#d62728",
    "c": "#2ca02c",
    "s1": "#9467bd",
    "s2": "#ff7f0e",
}
_PHASE_DASHES = {"a": "solid", "b": "dash", "c": "dot", "s1": "solid", "s2": "dash"}
ZERO_TOLERANCE = 1e-6  # p.u.; smaller values are solver noise, not data


def _as_runs(
    data: PowerFlowResult | dict[str, PowerFlowResult],
) -> dict[str, PowerFlowResult]:
    """``{label: result}``; a single result gets the empty label."""
    return {"": data} if isinstance(data, PowerFlowResult) else dict(data)


def plot_system_timeseries(
    data: PowerFlowResult | dict[str, PowerFlowResult],
    per_phase: bool = False,
) -> go.Figure:
    """Plot system-wide quantities over time.

    One result: one panel for the maximum and one for the minimum bus voltage
    (a line per phase), then a panel for every system total from
    ``PowerFlowResult.system_totals()`` (net load at the slack bus, load,
    generation, capacitor, battery and loss power), each as active and
    reactive power.

    ``{label: result}`` with several runs: maximum and minimum voltage and
    net active and reactive load, one line per run.

    Parameters
    ----------
    data : PowerFlowResult or dict of str to PowerFlowResult
        Results with a ``t`` column in their voltage tables.
    per_phase : bool
        Draw every power panel (net load, load, generation, ...) per phase
        instead of in total. Only applies to a single result.

    Returns
    -------
    fig : Plotly figure object
    """
    runs = _as_runs(data)
    for result in runs.values():
        if result.voltages is None or "t" not in result.voltages.columns:
            raise RuntimeError("Time-indexed voltage results are required.")
    if len(runs) > 1:
        return _system_timeseries_comparison(runs)
    return _system_timeseries_single(next(iter(runs.values())), per_phase)


_QUANTITY_LABELS = {
    "load": "Load",
    "generation": "Generation",
    "capacitor": "Capacitor",
    "battery": "Battery",
    "loss": "Loss",
}
_PART_LABELS = {"p": "Active Power", "q": "Reactive Power"}
_POWER_AXIS_TITLES = {"p": "Active power (p.u.)", "q": "Reactive power (p.u.)"}


def _power_name(quantity: str, part: str) -> str:
    """Panel name of a system total, e.g. ``Net Active Load`` or
    ``Generation Reactive Power`` (``part`` is "p" or "q")."""
    if quantity == "slack":  # power leaving the slack bus = the net load it serves
        return f"Net {_PART_LABELS[part].split()[0]} Load"
    label = _QUANTITY_LABELS.get(quantity, quantity.capitalize())
    return f"{label} {_PART_LABELS[part]}"


def _system_timeseries_single(
    result: PowerFlowResult, per_phase: bool = False
) -> go.Figure:
    """One panel per metric: max and min voltage (a line per phase), then each
    system total with its active (left) and reactive (right) power. With
    ``per_phase`` the power panels get a line per phase instead of the total."""
    v = _remove_empty_triplex_phases(result.voltages)
    phases = [ph for ph in _PHASE_ORDER if ph in v.columns]
    quantities = result.system_totals_by_phase()
    delta_t = _case_delta_t(result)
    by_t = v.groupby("t")[phases]

    # (row, column) -> (title, y-axis title, {trace name: (phase or None, series)})
    Series = dict[str, tuple[Optional[str], pd.Series]]
    panels: dict[tuple[int, int], tuple[str, str, Series]] = {}
    for col, stat in enumerate(("max", "min"), start=1):
        voltages = {ph.upper(): (ph, getattr(by_t, stat)()[ph]) for ph in phases}
        panels[(1, col)] = (f"{stat.capitalize()} voltage", "Voltage (p.u.)", voltages)
    names = list(dict.fromkeys(k.rsplit("_", 1)[0] for k in quantities))
    for row, quantity in enumerate(names, start=2):
        for col, part in enumerate("pq", start=1):
            by_phase = quantities.get(f"{quantity}_{part}")
            if by_phase is None:
                continue
            name = _power_name(quantity, part)
            lines: Series = {name: (None, by_phase.sum(axis=1))}
            if per_phase and any(ph in by_phase for ph in phases):
                lines = {
                    f"{name} {ph.upper()}": (ph, by_phase[ph])
                    for ph in phases
                    if ph in by_phase
                }
            panels[(row, col)] = (name, _POWER_AXIS_TITLES[part], lines)

    n_rows = max(row for row, _ in panels)
    fig = make_subplots(
        rows=n_rows,
        cols=2,
        shared_yaxes="rows",  # active and reactive (max and min) share one scale
        vertical_spacing=0.4 / n_rows,
        subplot_titles=[
            panels[(row, col)][0] if (row, col) in panels else ""
            for row in range(1, n_rows + 1)
            for col in (1, 2)
        ],
    )
    colors = px.colors.qualitative.Plotly
    for (row, col), (_, y_title, lines) in panels.items():
        for name, (phase, values) in lines.items():
            fig.add_trace(
                go.Scatter(
                    x=clock_times(values.index, delta_t),
                    y=values.to_numpy(),
                    mode="lines+markers",
                    name=name,
                    # Phase lines share a legend entry: hide A everywhere at once.
                    legendgroup=phase.upper() if phase else None,
                    showlegend=row == 1 and col == 1,
                    line=dict(
                        color=colors[phases.index(phase) % 10] if phase else colors[0]
                    ),
                ),
                row=row,
                col=col,
            )
        if col == 2 and (row, 1) in panels:
            continue  # shares the left panel's axis, so it needs no title of its own
        fig.update_yaxes(title_text=y_title, row=row, col=col)

    _label_time_axis(fig, delta_t)  # time format on every panel, title below
    for row in range(1, n_rows + 1):
        for col in (1, 2):
            if (row, col) not in panels:  # e.g. no reactive-only P panel
                fig.update_xaxes(visible=False, row=row, col=col)
                fig.update_yaxes(visible=False, row=row, col=col)
            elif (row + 1, col) in panels:
                fig.update_xaxes(title_text=None, row=row, col=col)
    fig.update_layout(height=max(420, 230 * n_rows))
    return fig


def _system_timeseries_comparison(runs: dict[str, PowerFlowResult]) -> go.Figure:
    titles = [
        "Max voltage (p.u.)",
        "Min voltage (p.u.)",
        f"{_power_name('slack', 'p')} (p.u.)",
        f"{_power_name('slack', 'q')} (p.u.)",
    ]
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, subplot_titles=titles, vertical_spacing=0.06
    )
    for i, (label, result) in enumerate(runs.items()):
        delta_t = _case_delta_t(result)
        v = result.voltages
        by_t = v.groupby("t")[[ph for ph in _PHASE_ORDER if ph in v.columns]]
        totals = result.system_totals()
        series = [
            by_t.max().max(axis=1),
            by_t.min().min(axis=1),
            totals.get("slack_p"),
            totals.get("slack_q"),
        ]
        for row, values in enumerate(series, start=1):
            if values is None:
                continue
            fig.add_trace(
                go.Scatter(
                    x=clock_times(values.index, delta_t),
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
    _label_time_axis(fig, _case_delta_t(next(iter(runs.values()))), row=4, col=1)
    fig.update_layout(height=900, title="System over time — runs compared")
    return fig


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


def _nonzero_phases(df: pd.DataFrame) -> list[str]:
    """Phase columns with at least one value larger than ``ZERO_TOLERANCE``."""
    return [
        ph
        for ph in _PHASE_COLORS
        if ph in df.columns and (df[ph].abs() > ZERO_TOLERANCE).any()
    ]


def _bus_sections(result: PowerFlowResult, bus_id: int) -> dict[str, pd.DataFrame]:
    """Rows of each per-phase result table at one bus, keyed by quantity."""
    return {
        "voltage": _rows_for(result.voltages, "id", bus_id),
        "p_flow": _rows_for(result.active_power_flows, "tb", bus_id),
        "q_flow": _rows_for(result.reactive_power_flows, "tb", bus_id),
        "p_load": _rows_for(result.active_power_loads, "id", bus_id),
        "q_load": _rows_for(result.reactive_power_loads, "id", bus_id),
        "p_gen": _rows_for(result.active_power_generation, "id", bus_id),
        "q_gen": _rows_for(result.reactive_power_generation, "id", bus_id),
        "p_bat": _rows_for(result.battery_active_power, "id", bus_id),
        "q_cap": _rows_for(result.capacitor_reactive_power, "id", bus_id),
    }


def plot_bus_timeseries(
    data: PowerFlowResult | dict[str, PowerFlowResult],
    bus_id: int,
    t: Optional[int] = None,
) -> go.Figure:
    """Time series of every result quantity at one bus.

    One row per quantity with data at the bus: voltage, power flowing into the
    bus from its parent branch, load, generation, battery, capacitor and SOC.
    Values below ``ZERO_TOLERANCE`` count as no data.

    Parameters
    ----------
    data : PowerFlowResult or dict of str to PowerFlowResult
        One result, or ``{label: result}`` to overlay runs (color = run,
        dash = phase).
    bus_id : int
        Bus ``id`` (not name).
    t : int, optional
        Time step to mark with a dotted vertical line.

    Returns
    -------
    fig : Plotly figure object
    """
    runs = _as_runs(data)
    comparing = len(runs) > 1
    first = next(iter(runs.values()))
    delta_t = _case_delta_t(first)
    from_name = _first(
        _rows_for(first.active_power_flows, "tb", bus_id), "from_name", "parent"
    )
    titles = {
        "voltage": "Voltage",
        "p_flow": f"Active power flow from {from_name}",
        "q_flow": f"Reactive power flow from {from_name}",
        "p_load": "Load Active Power",
        "q_load": "Load Reactive Power",
        "p_gen": "Generator Active Power",
        "q_gen": "Generator Reactive Power",
        "p_bat": "Battery Active Power",
        "q_cap": "Capacitor Reactive Power",
        "soc": "Battery SOC",
    }
    axis_titles = {
        key: "Reactive power (p.u.)" if key.startswith("q_") else "Active power (p.u.)"
        for key in titles
    }
    axis_titles |= {"voltage": "Voltage (p.u.)", "soc": "State of charge (%)"}
    sections = {label: _bus_sections(result, bus_id) for label, result in runs.items()}
    socs = {
        label: _rows_for(result.soc, "id", bus_id) for label, result in runs.items()
    }

    def has_data(key: str) -> bool:
        if key == "soc":
            return any(len(df) > 0 for df in socs.values())
        return any(_nonzero_phases(by_key[key]) for by_key in sections.values())

    keys = [key for key in titles if has_data(key)]
    if not keys:
        fig = go.Figure()
        fig.add_annotation(text="No results at this bus", showarrow=False)
        fig.update_layout(xaxis_visible=False, yaxis_visible=False)
        return fig

    # Comparing runs: a column per phase, so each panel holds one line per run.
    used = {
        ph
        for by_key in sections.values()
        for df in by_key.values()
        for ph in _nonzero_phases(df)
    }
    phase_columns = [ph for ph in _PHASE_COLORS if ph in used] if comparing else []
    n_cols = max(1, len(phase_columns))

    def panel_title(key: str, col: int) -> str:
        if not comparing or not phase_columns:
            return titles[key] if col == 0 else ""
        if key == "soc":  # SOC has no phase
            return titles[key] if col == 0 else ""
        return f"{titles[key]} · phase {phase_columns[col].upper()}"

    n_rows = len(keys)
    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        shared_xaxes=True,
        vertical_spacing=0.25 / n_rows,
        subplot_titles=[panel_title(key, col) for key in keys for col in range(n_cols)],
    )
    drawn: set[tuple[int, int]] = set()
    shown_in_legend = set()

    def _legend_key(label: str, series: str) -> tuple[str, str]:
        """One legend entry per run when comparing, else per phase (or SOC)."""
        return (label, "run") if comparing else (label, series)

    for i, label in enumerate(runs):
        run_color = RUN_COLORS[i % len(RUN_COLORS)]
        for row, key in enumerate(keys, start=1):
            if key == "soc":
                soc = socs[label]
                if len(soc) == 0:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=clock_times(soc["t"], delta_t),
                        y=soc["value"] * 100,
                        mode="lines+markers",
                        name="SOC" if not comparing else label,
                        legendgroup=label or "soc",
                        legendgrouptitle_text=None if comparing else label or None,
                        showlegend=_legend_key(label, "soc") not in shown_in_legend,
                        line=dict(color=run_color if comparing else "black"),
                    ),
                    row=row,
                    col=1,
                )
                drawn.add((row, 1))
                shown_in_legend.add(_legend_key(label, "soc"))
                continue
            df = sections[label][key]
            for ph in _nonzero_phases(df):
                col = phase_columns.index(ph) + 1 if comparing else 1
                fig.add_trace(
                    go.Scatter(
                        x=clock_times(df["t"], delta_t),
                        y=df[ph],
                        mode="lines+markers",
                        name=label if comparing else f"Phase {ph.upper()}",
                        legendgroup=label or ph,
                        legendgrouptitle_text=None if comparing else label or None,
                        showlegend=_legend_key(label, ph) not in shown_in_legend,
                        line=dict(color=run_color if comparing else _PHASE_COLORS[ph]),
                    ),
                    row=row,
                    col=col,
                )
                drawn.add((row, col))
                shown_in_legend.add(_legend_key(label, ph))

    for row, key in enumerate(keys, start=1):
        titled = False
        for col in range(1, n_cols + 1):
            if (row, col) not in drawn:  # e.g. a phase this quantity does not have
                fig.update_xaxes(visible=False, row=row, col=col)
                fig.update_yaxes(visible=False, row=row, col=col)
            elif not titled:
                fig.update_yaxes(title_text=axis_titles[key], row=row, col=col)
                titled = True

    name = _first(_rows_for(first.voltages, "id", bus_id), "name", bus_id)
    _label_time_axis(fig, delta_t)  # time format everywhere, title on the bottom row
    for row in range(1, n_rows):
        fig.update_xaxes(title_text=None, row=row)
    if t is not None and len(_time_steps(first, "voltages")) > 1:
        marker_time = clock_times([t], delta_t)[0]
        fig.add_vline(x=marker_time, line_dash="dot", line_color="gray")
    fig.update_layout(
        title=f"Bus {name}" + (" — runs compared" if comparing else ""),
        height=max(400, 180 * n_rows),
        margin=dict(t=60, b=40, l=60, r=20),
    )
    return fig


def calculate_nodal_distances(case):
    """
    Calculate the distance (number of hops) from each bus to the source (swing) bus.

    Parameters
    ----------
    case : Case
        Case object containing network data

    Returns
    -------
    dict
        Dictionary mapping bus id to distance from source bus
    """
    from collections import deque

    # Find real or decomposed input swing bus.
    swing_buses = case.bus_data[case.bus_data.bus_type.isin(SOURCE_BUS_TYPES)]
    source_bus = swing_buses.at[swing_buses.index[0], "id"]

    # Build adjacency list
    adjacency = {}
    for idx, branch in case.branch_data.iterrows():
        fb = int(branch["fb"])
        tb = int(branch["tb"])

        if fb not in adjacency:
            adjacency[fb] = []
        if tb not in adjacency:
            adjacency[tb] = []

        adjacency[fb].append(tb)
        adjacency[tb].append(fb)

    # BFS to find distances from source bus
    distances = {source_bus: 0}
    queue = deque([source_bus])

    while queue:
        node = queue.popleft()
        for neighbor in adjacency.get(node, []):
            if neighbor not in distances:
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)

    return distances


_PHASE_ORDER = PHASE_COLUMNS


def _time_steps(data, attr) -> list:
    """Sorted time steps found in the wide frames of a result, frame, or dict of them."""
    items = data.values() if isinstance(data, dict) else [data]
    steps = set()
    for item in items:
        frame = getattr(item, attr) if isinstance(item, PowerFlowResult) else item
        if isinstance(frame, pd.DataFrame) and "t" in frame.columns:
            steps.update(frame["t"].unique())
    return sorted(steps)


def _with_time_slider(build, steps) -> go.Figure:
    """Animate ``build(t)`` figures over ``steps`` with a slider and play button."""
    figs = [build(s) for s in steps]
    fig = figs[0]
    y = [v for f in figs for tr in f.data for v in tr.y if v is not None]
    pad = 0.05 * (max(y) - min(y)) or 0.01
    fig.update_yaxes(range=[min(y) - pad, max(y) + pad])
    fig.frames = [go.Frame(data=f.data, name=str(s)) for f, s in zip(figs, steps)]
    no_anim = dict(frame=dict(duration=0, redraw=True), mode="immediate")
    fig.update_layout(
        sliders=[
            dict(
                currentvalue=dict(prefix="t = "),
                steps=[
                    dict(label=str(s), method="animate", args=[[str(s)], no_anim])
                    for s in steps
                ],
            )
        ],
        updatemenus=[
            dict(
                type="buttons",
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[None, dict(frame=dict(duration=200, redraw=True))],
                    )
                ],
            )
        ],
    )
    return fig


def _wide_to_long_voltages(v: pd.DataFrame, label: str, t=None) -> pd.DataFrame:
    v = _choose_t(_remove_empty_triplex_phases(v), t=t)
    if "id" not in v.columns:
        v["id"] = v.index
    if "name" not in v.columns:
        v["name"] = v["id"]
    phases = [p for p in _PHASE_ORDER if p in v.columns]
    long = v.melt(
        id_vars=["id", "name"], value_vars=phases, var_name="phase", value_name="value"
    )
    long["algorithm"] = label
    return long.dropna(subset=["value"])


def _tidy_voltages(v_data, t=None) -> pd.DataFrame:
    """Accept a PowerFlowResult, wide DataFrame, {label: result|DataFrame}, or tidy rows."""
    if isinstance(v_data, PowerFlowResult):
        v_data = {"result": v_data}
    if isinstance(v_data, dict):
        frames = [
            _wide_to_long_voltages(
                item.voltages if isinstance(item, PowerFlowResult) else item, label, t
            )
            for label, item in v_data.items()
        ]
        return pd.concat(frames, ignore_index=True)
    if "phase" in v_data.columns:
        return v_data.copy()
    return _wide_to_long_voltages(v_data, "result", t)


def plot_voltage_vs_distance(
    case,
    v_data,
    title="Voltage vs Distance from Source",
    color_by="algorithm",
    include_secondary_phases=True,
    t=None,
    reference=None,
):
    """
    Plot voltage vs hop distance from the source bus, one panel per phase.
    Lines follow the network topology (from-bus to to-bus connections).

    Parameters
    ----------
    case : Case
        Case object used for distances and branch topology
    v_data : PowerFlowResult, pd.DataFrame, or dict
        A result, a wide voltage DataFrame, a ``{label: result or DataFrame}``
        dict, or tidy rows with columns id, name, algorithm, phase, value.
    title : str
        Plot title
    color_by : str
        Column of the tidy data used for color grouping (e.g., "algorithm")
    include_secondary_phases : bool, optional
        If False, only phases a, b, c are plotted. Empty phases are always dropped.
    t : int, optional
        Time step to plot. If None and the data has several, a slider animates them.
    reference : str, optional
        Group in ``color_by`` to subtract from the others, so voltage
        differences are plotted instead of voltages.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    steps = _time_steps(v_data, "voltages")
    if t is None and len(steps) > 1:
        return _with_time_slider(
            lambda s: plot_voltage_vs_distance(
                case, v_data, title, color_by, include_secondary_phases, s, reference
            ),
            steps,
        )
    v = _tidy_voltages(v_data, t)
    if not include_secondary_phases:
        v = v[v["phase"].isin(["a", "b", "c"])]

    if reference is not None:
        ref = v[v[color_by] == reference].set_index(["id", "phase"])["value"]
        v = v[v[color_by] != reference].copy()
        keys = pd.MultiIndex.from_frame(v[["id", "phase"]])
        v["value"] = v["value"].to_numpy() - ref.reindex(keys).to_numpy()
        v = v.dropna(subset=["value"])
    else:
        v = v.copy()

    v["distance"] = v["id"].map(calculate_nodal_distances(case))
    phases = [p for p in _PHASE_ORDER if p in set(v["phase"])]
    groups = list(v[color_by].unique())
    palette = px.colors.qualitative.Plotly
    if len(groups) > len(palette):
        palette = px.colors.qualitative.Alphabet
    color_map = {g: palette[i % len(palette)] for i, g in enumerate(groups)}
    y_label = "Voltage difference (pu)" if reference is not None else "Voltage (pu)"

    fig = make_subplots(
        rows=1,
        cols=len(phases),
        subplot_titles=[f"Phase {p.upper()}" for p in phases],
        shared_yaxes=True,
    )
    segments = case.branch_data[["fb", "tb"]].astype(int).to_numpy()

    for col, phase in enumerate(phases, 1):
        for group in groups:
            rows = v[(v[color_by] == group) & (v["phase"] == phase)]
            value = dict(zip(rows["id"], rows["value"]))
            dist = dict(zip(rows["id"], rows["distance"]))
            name = dict(zip(rows["id"], rows["name"]))

            def hover(i):
                return (
                    f"<b>{name[i]}</b><br>ID: {i}<br>{y_label}: {value[i]:.4f}"
                    f"<br><b>{color_by}:</b> {group}"
                )

            # None separators break the line so all branches share one trace.
            x, y, text = [], [], []
            for fb, tb in segments:
                if fb in value and tb in value:
                    x += [dist[fb], dist[tb], None]
                    y += [value[fb], value[tb], None]
                    text += [hover(fb), hover(tb), None]
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    text=text,
                    hoverinfo="text",
                    mode="lines+markers",
                    name=str(group),
                    line=dict(color=color_map[group], width=1),
                    marker=dict(size=4, color=color_map[group]),
                    legendgroup=str(group),
                    showlegend=(col == 1),
                ),
                row=1,
                col=col,
            )

    _label_distance_axis(fig, len(phases))
    fig.update_yaxes(title_text=y_label, row=1, col=1)
    fig.update_layout(title_text=title, hovermode="closest")

    return fig


_FLOW_KEYS = ["fb", "tb", "from_name", "to_name"]
_FLOW_ATTRS = {"active": "active_power_flows", "reactive": "reactive_power_flows"}


def _flow_attr(power_type: str) -> str:
    """PowerFlowResult attribute holding the flows of ``power_type``."""
    if power_type not in _FLOW_ATTRS:
        raise ValueError(
            f"power_type must be 'active' or 'reactive', got '{power_type}'"
        )
    return _FLOW_ATTRS[power_type]


def _wide_to_long_flows(f: pd.DataFrame, label: str, t=None) -> pd.DataFrame:
    f = _choose_t(_remove_empty_triplex_phases(f), t=t)
    phases = [p for p in _PHASE_ORDER if p in f.columns]
    long = f.melt(
        id_vars=_FLOW_KEYS, value_vars=phases, var_name="phase", value_name="value"
    )
    long["algorithm"] = label
    return long.dropna(subset=["value"])


def _tidy_flows(flow_data, power_type="active", t=None) -> pd.DataFrame:
    """Accept a PowerFlowResult, wide DataFrame, {label: result|DataFrame}, or tidy rows."""
    attr = _flow_attr(power_type)

    def wide_frame(item):
        if not isinstance(item, PowerFlowResult):
            return item
        frame = getattr(item, attr)
        if frame is None:
            raise RuntimeError(f"No {power_type} power flow results available.")
        return frame

    if isinstance(flow_data, PowerFlowResult):
        flow_data = {"result": flow_data}
    if isinstance(flow_data, dict):
        frames = [
            _wide_to_long_flows(wide_frame(item), label, t)
            for label, item in flow_data.items()
        ]
        return pd.concat(frames, ignore_index=True)
    if "phase" in flow_data.columns:
        return flow_data.copy()
    return _wide_to_long_flows(flow_data, "result", t)


def plot_line_flow_vs_distance(
    case,
    flow_data,
    flow_name=None,
    title="Line Flow vs Distance from Source",
    color_by="algorithm",
    include_secondary_phases=True,
    t=None,
    reference=None,
    power_type="active",
):
    """
    Plot line flow vs hop distance from the source bus, one panel per phase.
    Each branch's flow is plotted at its to-bus and joined to the flow of the
    branch feeding its from-bus. Branches with no upstream branch are single points.

    Parameters
    ----------
    case : Case
        Case object used for distances and branch topology
    flow_data : PowerFlowResult, pd.DataFrame, or dict
        A result, a wide flow DataFrame (fb, tb, from_name, to_name, a, b, c, ...),
        a ``{label: result or DataFrame}`` dict, or tidy rows with columns
        fb, tb, from_name, to_name, algorithm, phase, value.
    flow_name : str, optional
        Flow label for hover text and the y-axis. Defaults to "<Power_type> Power".
    title : str
        Plot title
    color_by : str
        Column of the tidy data used for color grouping (e.g., "algorithm")
    include_secondary_phases : bool, optional
        If False, only phases a, b, c are plotted. Empty phases are always dropped.
    t : int, optional
        Time step to plot. If None and the data has several, a slider animates them.
    reference : str, optional
        Group in ``color_by`` to subtract from the others, so flow
        differences are plotted instead of flows.
    power_type : str
        "active" or "reactive"; selects the flows when results are passed.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    steps = _time_steps(flow_data, _flow_attr(power_type))
    if t is None and len(steps) > 1:
        return _with_time_slider(
            lambda s: plot_line_flow_vs_distance(
                case,
                flow_data,
                flow_name,
                title,
                color_by,
                include_secondary_phases,
                s,
                reference,
                power_type,
            ),
            steps,
        )
    if flow_name is None:
        flow_name = f"{power_type.capitalize()} Power"
    f = _tidy_flows(flow_data, power_type, t)
    if not include_secondary_phases:
        f = f[f["phase"].isin(["a", "b", "c"])]

    if reference is not None:
        keys = ["fb", "tb", "phase"]
        ref = f[f[color_by] == reference].set_index(keys)["value"]
        f = f[f[color_by] != reference].copy()
        f["value"] = (
            f["value"].to_numpy()
            - ref.reindex(pd.MultiIndex.from_frame(f[keys])).to_numpy()
        )
        f = f.dropna(subset=["value"])
    else:
        f = f.copy()

    distances = calculate_nodal_distances(case)
    f["fb"] = f["fb"].astype(int)
    f["tb"] = f["tb"].astype(int)
    phases = [p for p in _PHASE_ORDER if p in set(f["phase"])]
    groups = list(f[color_by].unique())
    palette = px.colors.qualitative.Plotly
    if len(groups) > len(palette):
        palette = px.colors.qualitative.Alphabet
    color_map = {g: palette[i % len(palette)] for i, g in enumerate(groups)}
    if reference is not None:
        y_label = f"{flow_name} difference"
    else:
        y_label = f"{flow_name} (p.u.)" if "Power" in flow_name else flow_name

    fig = make_subplots(
        rows=1,
        cols=len(phases),
        subplot_titles=[f"Phase {p.upper()}" for p in phases],
        shared_yaxes=True,
    )

    for col, phase in enumerate(phases, 1):
        for group in groups:
            rows = f[(f[color_by] == group) & (f["phase"] == phase)]
            # Branches keyed by to-bus: each bus has one feeding branch in a tree.
            by_tb = {
                r.tb: (r.fb, r.value, r.from_name, r.to_name) for r in rows.itertuples()
            }

            def hover(tb):
                fb, value, from_name, to_name = by_tb[tb]
                return (
                    f"<b>From:</b> {from_name} (ID: {fb})<br>"
                    f"<b>To:</b> {to_name} (ID: {tb})<br>"
                    f"<b>{y_label}:</b> {value:.4f}<br>"
                    f"<b>{color_by}:</b> {group}"
                )

            # None separators break the line so all branches share one trace.
            x, y, text = [], [], []
            for fb, tb in case.branch_data[["fb", "tb"]].astype(int).to_numpy():
                if tb not in by_tb:
                    continue
                if fb in by_tb:
                    x.append(distances[fb])
                    y.append(by_tb[fb][1])
                    text.append(hover(fb))
                x += [distances[tb], None]
                y += [by_tb[tb][1], None]
                text += [hover(tb), None]
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    text=text,
                    hoverinfo="text",
                    mode="lines+markers",
                    name=str(group),
                    line=dict(color=color_map[group], width=1),
                    marker=dict(size=4, color=color_map[group]),
                    legendgroup=str(group),
                    showlegend=(col == 1),
                ),
                row=1,
                col=col,
            )

    _label_distance_axis(fig, len(phases))
    fig.update_yaxes(title_text=y_label, row=1, col=1)
    fig.update_layout(title_text=title, hovermode="closest")

    return fig


def plot_network(
    model: LinDistBase | Case,
    result: Optional[PowerFlowResult] = None,
    v: Optional[pd.DataFrame] = None,
    s: Optional[pd.DataFrame] = None,
    p_flow: Optional[pd.DataFrame] = None,
    q_flow: Optional[pd.DataFrame] = None,
    p_gen: Optional[pd.DataFrame] = None,
    q_gen: Optional[pd.DataFrame] = None,
    p_bat: Optional[pd.DataFrame] = None,
    soc: Optional[pd.DataFrame] = None,
    v_min: float = 0.95,
    v_max: float = 1.05,
    show_phases: str = "abc",
    show_reactive_power: bool = False,
    t: Optional[int] = None,
    line_width: Optional[str] = None,
) -> go.Figure:
    """
    Plot the distribution network showing voltage and power results.
    Parameters
    ----------
    model : LinDistBase
    result: PowerFlowResult, (default=None) result of solver containing all results. Overrides other dataframe arguments.
    v : pd.DataFrame, (default=None) Dataframe containing voltage magnitudes for each bus.
    s : pd.DataFrame, (default=None) Dataframe containing power flows for each branch. Either s or p_flow and q_flow should be provided.
    p_flow : pd.DataFrame, (default=None) Dataframe containing power flows for each branch.
    q_flow : pd.DataFrame, (default=None) Dataframe containing power flows for each branch.
    p_gen : pd.DataFrame, (default=None) Dataframe containing actve power generated by each generator.
    q_gen : pd.DataFrame, (default=None) Dataframe containing reactive power generated by each generator.
    p_bat : pd.DataFrame, (default=None) Dataframe containing actve power generated by each battery.
    soc : pd.DataFrame, (default=None) Dataframe containing fractional state of charge of each battery.
    v_min : (default=0.95) Used for scaling node colors.
    v_max : (default=1.05) Used for scaling node colors.
    show_phases : (default="abc") valid options: "a", "b", "c", or "abc"
    show_reactive_power : (default=False) If True, show reactive power flows instead of active power flows.
    line_width : (default=None) Branch quantity drawn as line width: "p" or "q"
        (power flow), or, when ``result`` has currents, "i" (current magnitude),
        "i2r" or "i2x" (series losses I^H R I, I^H X I). None follows
        ``show_reactive_power``.

    Returns
    -------
    fig: plotly.graph_objects.Figure
    """
    # The drawing code looks devices up by bus id, and results are per bus.
    model = legacy_device_case(model, include_gen_shape=False)
    if result is not None:
        # Extract data from result
        v = result.voltages
        p_flow = result.active_power_flows
        q_flow = result.reactive_power_flows
        p_gen = result.active_power_generation
        q_gen = result.reactive_power_generation
        p_bat = result.battery_active_power
        soc = result.soc

    # Remove empty triplex phases
    if v is not None:
        v = _remove_empty_triplex_phases(v)
    if s is not None:
        s = _remove_empty_triplex_phases(s)
    if p_flow is not None:
        p_flow = _remove_empty_triplex_phases(p_flow)
    if q_flow is not None:
        q_flow = _remove_empty_triplex_phases(q_flow)
    if p_gen is not None:
        p_gen = _remove_empty_triplex_phases(p_gen)
    if q_gen is not None:
        q_gen = _remove_empty_triplex_phases(q_gen)
    if p_bat is not None:
        p_bat = _remove_empty_triplex_phases(p_bat)

    # validate phases
    if show_phases.lower() not in ["a", "b", "c", "abc"]:
        raise ValueError("Invalid phase. Must be 'a', 'b', 'c', or 'abc'.")
    show_phases = show_phases.lower()
    phase_list = sorted([ph.lower() for ph in show_phases])
    bus_data = model.bus_data.copy()
    branch_data = model.branch_data.copy()
    gen_data = model.gen_data.copy()
    cap_data = model.cap_data.copy()
    bat_data = (
        model.bat_data.copy()
        if hasattr(model, "bat_data") and model.bat_data is not None
        else None
    )

    node_size = 10
    edge_scale = 10
    edge_min = 1

    width_quantity = line_width or ("q" if show_reactive_power else "p")
    if width_quantity not in LINE_WIDTH_LABELS:
        raise ValueError(f"line_width must be one of {list(LINE_WIDTH_LABELS)}.")
    width_values = None
    if width_quantity in CURRENT_LINE_WIDTHS:
        if result is None or result.currents is None:
            raise ValueError(
                f"line_width={width_quantity!r} needs a result with currents."
            )
        width_values = branch_current_values(
            model.branch_data,
            result.currents,
            result.current_angles,
            width_quantity,
            phase_list,
        )

    # Compute global max power flow magnitude for consistent line thickness across frames
    _phase_cols = [
        c for c in PHASE_COLUMNS if p_flow is not None and c in p_flow.columns
    ]
    _global_p_max = (
        float(p_flow[_phase_cols].fillna(0).sum(axis=1).abs().max())
        if _phase_cols
        else None
    )
    _phase_cols_q = [
        c for c in PHASE_COLUMNS if q_flow is not None and c in q_flow.columns
    ]
    _global_q_max = (
        float(q_flow[_phase_cols_q].fillna(0).sum(axis=1).abs().max())
        if _phase_cols_q
        else None
    )

    # --- original static processing (unchanged) ---
    bus_data = _process_bus_data(bus_data, v, phase_list, t)
    reg_data = getattr(model, "reg_data", None)
    _separate_regulator_buses(bus_data, model.branch_data, reg_data)
    reg_taps = result.reg_taps if result is not None else None
    tap_ratios = result.tap_ratios if result is not None else None
    branch_data = _process_branch_data(
        branch_data,
        bus_data,
        s,
        p_flow,
        q_flow,
        phase_list,
        edge_scale,
        edge_min,
        t,
        p_max=_global_p_max,
        q_max=_global_q_max,
    )
    _set_line_width(branch_data, width_quantity, width_values, t, edge_scale, edge_min)
    gen_data = _process_gen_data(gen_data, p_gen, q_gen, t)
    bat_data = _process_bat_data(bat_data, p_bat, soc, t)

    node_trace = _make_node_trace(bus_data, node_size, v_max, v_min)
    cap_trace, gen_trace, bat_trace, substation_trace = _make_asset_markers(
        bus_data, cap_data, gen_data, bat_data, node_size
    )
    max_width = edge_min + edge_scale
    edge_traces = _make_edge_traces(
        branch_data, show_phases, show_reactive_power, max_width
    )
    reverse_flow_markers_trace = _make_reverse_flow_marker_trace(
        branch_data, node_size, show_reactive_power
    )
    regulator_trace = _make_regulator_trace(
        bus_data, reg_data, reg_taps, tap_ratios, node_size, t
    )
    node_trace.text = _make_hover_text(
        branch_data, bus_data, cap_data, gen_data, bat_data
    )
    title = _make_title(show_phases, show_reactive_power, width_quantity)

    fig = go.Figure(
        data=[
            *edge_traces,
            substation_trace,
            reverse_flow_markers_trace,
            bat_trace,
            cap_trace,
            regulator_trace,
            gen_trace,
            node_trace,
        ]
    )

    # --- animation (only when t is not explicitly given and multiple steps exist) ---
    animation_times = _get_animation_times(
        v, s, p_flow, q_flow, p_gen, q_gen, p_bat, soc
    )
    if t is None and len(animation_times) > 1:
        bat_data_raw = (
            model.bat_data.copy()
            if hasattr(model, "bat_data") and model.bat_data is not None
            else None
        )
        frames = []
        for t_step in animation_times:
            _bd = _process_bus_data(model.bus_data.copy(), v, phase_list, t_step)
            _separate_regulator_buses(_bd, model.branch_data, reg_data)
            _brd = _process_branch_data(
                model.branch_data.copy(),
                _bd,
                s,
                p_flow,
                q_flow,
                phase_list,
                edge_scale,
                edge_min,
                t_step,
                p_max=_global_p_max,
                q_max=_global_q_max,
            )
            _set_line_width(
                _brd, width_quantity, width_values, t_step, edge_scale, edge_min
            )
            _gd = _process_gen_data(model.gen_data.copy(), p_gen, q_gen, t_step)
            _btd = _process_bat_data(
                bat_data_raw.copy() if bat_data_raw is not None else None,
                p_bat,
                soc,
                t_step,
            )
            _nt = _make_node_trace(_bd, node_size, v_max, v_min)
            _ct, _gt, _btt, _st = _make_asset_markers(
                _bd, cap_data, _gd, _btd, node_size
            )
            _ets = _make_edge_traces(_brd, show_phases, show_reactive_power, max_width)
            _rfmt = _make_reverse_flow_marker_trace(
                _brd, node_size, show_reactive_power
            )
            _rt = _make_regulator_trace(
                _bd, reg_data, reg_taps, tap_ratios, node_size, t_step
            )
            _nt.text = _make_hover_text(_brd, _bd, cap_data, _gd, _btd)
            frames.append(
                go.Frame(
                    data=[*_ets, _st, _rfmt, _btt, _ct, _rt, _gt, _nt],
                    name=str(t_step),
                )
            )
        fig.frames = frames
        fig.update_layout(
            sliders=[
                {
                    "active": 0,
                    "x": 0.1,
                    "y": -0.05,
                    "len": 0.8,
                    "steps": [
                        {
                            "label": str(ts),
                            "method": "animate",
                            "args": [
                                [str(ts)],
                                {
                                    "mode": "immediate",
                                    "frame": {"duration": 0, "redraw": True},
                                    "transition": {"duration": 0},
                                },
                            ],
                        }
                        for ts in animation_times
                    ],
                }
            ],
        )

    fig.update_layout(
        # Three-line title at the top, clear of the legend row above the plot.
        title=dict(text=title, y=0.97, yanchor="top"),
        plot_bgcolor="White",
        paper_bgcolor="White",
        title_font_color="Black",
        legend_font_color="Black",
        legend_bgcolor="White",
        margin=dict(t=140, b=10, l=10, r=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        legend=dict(
            orientation="h", x=0, y=1, yanchor="bottom", bgcolor="rgba(0,0,0,0)"
        ),
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif"),
        dragmode="pan",
    )

    return fig


LINE_WIDTH_LABELS = {
    "p": "<i>active</i> power flow",
    "q": "<i>reactive</i> power flow",
    "i": "current magnitude",
    "i2r": "I²R loss",
    "i2x": "I²X loss",
}
CURRENT_LINE_WIDTHS = ("i", "i2r", "i2x")


def branch_current_values(
    branch_data: pd.DataFrame,
    currents: pd.DataFrame,
    current_angles: Optional[pd.DataFrame],
    quantity: str,
    phases: list[str],
) -> pd.DataFrame:
    """Per-branch current magnitude or series loss, summed over ``phases``.

    Parameters
    ----------
    branch_data : pd.DataFrame
        Case branch table with ``fb``, ``tb`` and ``r_aa``...``x_cc`` (p.u.).
    currents, current_angles : pd.DataFrame
        Result tables (``fb``, ``tb``, ``t``, phase columns): magnitudes in p.u.
        and angles in degrees. Without angles, losses use only the self
        impedance terms ``|I_k|^2 Z_kk``.
    quantity : {"i", "i2r", "i2x"}
        ``"i"`` = sum of phase magnitudes; ``"i2r"``/``"i2x"`` = phase k's share
        ``sum_j z_kj Re(conj(I_k) I_j)`` of ``I^H R I`` / ``I^H X I``.
    phases : list of str
        Phases to include (any of a, b, c; s1/s2 count for ``"i"`` only).

    Returns
    -------
    pd.DataFrame
        Columns ``tb``, ``t``, ``value``.
    """
    mags = currents if "t" in currents else currents.assign(t=0)
    keys = ["fb", "tb", "t"]
    if quantity == "i":
        columns = [ph for ph in phases + ["s1", "s2"] if ph in mags]
        values = mags[columns].fillna(0).sum(axis=1)
        return pd.DataFrame({"tb": mags.tb, "t": mags.t, "value": values.to_numpy()})

    abc = [ph for ph in ("a", "b", "c") if ph in mags]
    data = mags[keys + abc].merge(branch_data, on=["fb", "tb"], how="left")
    current = {ph: data[ph].fillna(0).to_numpy(dtype=float) for ph in abc}
    use_angles = current_angles is not None
    if current_angles is not None:
        angles = current_angles if "t" in current_angles else current_angles.assign(t=0)
        angle_data = data[keys].merge(angles[keys + abc], on=keys, how="left")
        for ph in abc:
            radians = np.deg2rad(angle_data[ph].fillna(0).to_numpy(dtype=float))
            current[ph] = current[ph] * np.exp(1j * radians)

    prefix = "r" if quantity == "i2r" else "x"
    total = np.zeros(len(data))
    for k in (ph for ph in phases if ph in abc):
        for j in abc if use_angles else [k]:
            column = f"{prefix}_{''.join(sorted(k + j))}"
            z = data[column].fillna(0).to_numpy(dtype=float)
            total += z * np.real(np.conj(current[k]) * current[j])
    return pd.DataFrame({"tb": data.tb, "t": data.t, "value": total})


def _set_line_width(branch_data, quantity, width_values, t, edge_scale, edge_min):
    """Store the normalized line width for ``quantity`` in ``branch_data.w_norm``.

    Current-based widths are scaled by the maximum over all time steps so a
    time slider keeps one scale.
    """
    if quantity in ("p", "q"):
        branch_data["w_norm"] = branch_data[f"{quantity}_norm"]
        return
    if width_values is None:
        raise ValueError(f"line_width={quantity!r} needs per-branch current values.")
    values = width_values
    if t is None and "t" in values:
        t = values.t.min()
    if t is not None:
        values = values.loc[values.t == t]
    by_tb = values.groupby("tb")["value"].sum()
    magnitude = branch_data.tb.map(by_tb).fillna(0).abs()
    peak = float(width_values["value"].abs().max())
    if peak > 0:
        branch_data["w_norm"] = magnitude.to_numpy() / peak * edge_scale + edge_min
    else:
        branch_data["w_norm"] = edge_min


def _get_animation_times(*dfs) -> list:
    """Return sorted unique integer time steps from the first dataframe with a 't' column."""
    for df in dfs:
        if df is not None and isinstance(df, pd.DataFrame) and "t" in df.columns:
            try:
                times = sorted(int(v) for v in df["t"].dropna().unique())
                if len(times) > 1:
                    return times
            except (TypeError, ValueError):
                pass
    return []


REGULATOR_GAP = 0.08  # min distance between a regulator's buses; the plot spans ~2
MIN_BUS_SPACING = REGULATOR_GAP / 2  # buses moved by a regulator stay this far apart
COINCIDENT = 1e-6  # buses closer than this are drawn as one point


def _neighbor_map(branch_data, from_col, to_col):
    """``{bus: [adjacent buses]}`` following branches from ``from_col`` to ``to_col``."""
    neighbors: dict[int, list[int]] = {}
    for a, b in zip(branch_data[from_col], branch_data[to_col]):
        neighbors.setdefault(a, []).append(b)
    return neighbors


def _reachable_buses(neighbors, bus_id):
    """``bus_id`` and every bus reached from it through ``neighbors``."""
    found, pending = [], [bus_id]
    while pending:
        bus = pending.pop()
        if bus not in found:
            found.append(bus)
            pending.extend(neighbors.get(bus, []))
    return found


def _mean_direction(vectors):
    """Average of the unit vectors of ``vectors`` (nonzero ones), or None."""
    units = [v / np.hypot(*v) for v in vectors if np.hypot(*v) > 1e-9]
    return np.mean(units, axis=0) if units else None


def _nearest_apart_direction(xy, neighbors, start, origin):
    """Unit direction from ``origin`` to the closest buses (in hops from ``start``)
    that are not at ``origin``; None if every bus reached is at ``origin``."""
    level, seen = [start], {start}
    while level:
        direction = _mean_direction([xy.loc[bus].to_numpy() - origin for bus in level])
        if direction is not None:
            return direction
        next_level = []
        for bus in level:
            for neighbor in neighbors.get(bus, []):
                if neighbor not in seen:
                    seen.add(neighbor)
                    next_level.append(neighbor)
        level = next_level
    return None


def _regulator_direction(xy, children, parents, fb, tb):
    """The way to push a regulator's downstream bus away from its source bus.

    In order: the branch's own direction; the direction the feeder continues
    downstream of the regulator; the direction it was heading when it arrived;
    away from the nearest unrelated buses. Co-located buses carry no direction,
    so each step looks further along the feeder.
    """
    source, target = xy.loc[fb].to_numpy(), xy.loc[tb].to_numpy()
    direction = _mean_direction([target - source])
    if direction is None:
        direction = _nearest_apart_direction(xy, children, tb, target)
    if direction is None:
        behind = _nearest_apart_direction(xy, parents, fb, source)
        direction = None if behind is None else -behind
    if direction is None:
        downstream = _reachable_buses(children, tb)
        others = xy.drop(index=[*downstream, fb])
        away = source - others.to_numpy()
        nearest = np.argsort(np.hypot(away[:, 0], away[:, 1]))[:5]
        direction = _mean_direction(away[nearest]) if len(others) else None
    if direction is None or np.hypot(*direction) < 1e-9:
        return np.array([1.0, 0.0])  # nothing to go by; this should be rare
    return direction / np.hypot(*direction)


def _least_crowded(direction, source, target, others):
    """``direction``, or its smallest rotation that keeps the regulator icon and
    the moved bus at least ``REGULATOR_GAP / 2`` from the ``others`` buses.
    Falls back to the roomiest rotation tried."""
    if len(others) == 0:
        return direction
    best, best_clearance = direction, -1.0
    distance = float(np.hypot(*(target - source)))
    for degrees in (0, 30, -30, 60, -60, 90, -90):
        angle = np.radians(degrees)
        turn = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        rotated = turn @ direction
        moved = target + rotated * (REGULATOR_GAP - distance)
        icon = (source + moved) / 2
        clearance = min(np.hypot(*(others - point).T).min() for point in (icon, moved))
        if clearance >= REGULATOR_GAP / 2 - 1e-9:
            return rotated
        if clearance > best_clearance:
            best, best_clearance = rotated, clearance
    return best


def _push_clear(position, anchor, direction):
    """``position`` moved forward along ``direction`` until it is ``MIN_BUS_SPACING``
    from ``anchor`` (not moved if it is already beyond that, ahead of ``anchor``)."""
    offset = position - anchor
    along = float(offset @ direction)
    reach = -along + np.sqrt(max(along**2 - offset @ offset + MIN_BUS_SPACING**2, 0))
    return position + direction * max(reach, 0.0)


def _move_downstream_bus(xy, children, source, tb, shift, direction):
    """Move ``tb`` by ``shift``, disturbing as few other buses as possible.

    A bus drawn at the same point as the one before it moves with it. Any other
    downstream bus moves only if it would be left crowding the moved bus or the
    regulator icon halfway between ``source`` and ``tb``, and then only far
    enough (along ``direction``) to leave ``MIN_BUS_SPACING``; that can cascade
    down the feeder.
    """
    start = {tb: xy.loc[tb].to_numpy()}
    xy.loc[tb] = start[tb] + shift
    icon = (xy.loc[source].to_numpy() + xy.loc[tb].to_numpy()) / 2
    pending = [tb]
    while pending:
        bus = pending.pop()
        bus_position = xy.loc[bus].to_numpy()
        crowding = [bus_position, icon] if bus == tb else [bus_position]
        for child in children.get(bus, []):
            position = xy.loc[child].to_numpy()
            if np.hypot(*(position - start[bus])) < COINCIDENT:
                new_position = position + (bus_position - start[bus])
            elif any(
                np.hypot(*(position - point)) < MIN_BUS_SPACING for point in crowding
            ):
                new_position = _push_clear(position, bus_position, direction)
            else:
                continue
            start[child] = position
            xy.loc[child] = new_position
            pending.append(child)


def _separate_regulator_buses(bus_data, branch_data, reg_data):
    """Make room for the regulator icon on each regulator branch.

    Where a regulator's two buses are closer than ``REGULATOR_GAP`` (usually the
    same point), the downstream bus moves away from the source bus along the line
    (see ``_regulator_direction``), turned away from other buses if they crowd
    the icon. Buses beyond it move only as needed to avoid crowding
    (see ``_move_downstream_bus``). Changes ``bus_data`` x and y in place.
    """
    if reg_data is None or len(reg_data) == 0:
        return
    xy = bus_data.set_index("id")[["x", "y"]].astype(float)
    children = _neighbor_map(branch_data, "fb", "tb")
    parents = _neighbor_map(branch_data, "tb", "fb")
    for fb, tb in zip(reg_data.fb, reg_data.tb):
        distance = float(np.hypot(*(xy.loc[tb].to_numpy() - xy.loc[fb].to_numpy())))
        if distance >= REGULATOR_GAP:
            continue
        direction = _regulator_direction(xy, children, parents, fb, tb)
        downstream = _reachable_buses(children, tb)
        others = xy.drop(index=[*downstream, fb]).to_numpy()
        direction = _least_crowded(
            direction, xy.loc[fb].to_numpy(), xy.loc[tb].to_numpy(), others
        )
        shift = direction * (REGULATOR_GAP - distance)
        _move_downstream_bus(xy, children, fb, tb, shift, direction)
    bus_data["x"] = bus_data["id"].map(xy["x"])
    bus_data["y"] = bus_data["id"].map(xy["y"])


def _regulator_row(frame, fb, tb, t):
    """The row of a regulator tap/ratio table for branch ``fb``-``tb`` at ``t``, or None."""
    if frame is None or len(frame) == 0:
        return None
    at_t = _choose_t(frame, t)
    match = at_t.loc[(at_t.fb == fb) & (at_t.tb == tb)]
    return match.iloc[0] if len(match) > 0 else None


def _regulator_hover(row, bus_names, reg_taps, tap_ratios, t):
    """Hover text of one regulator: its tap position (and ratio) on each phase."""
    taps = _regulator_row(reg_taps, row.fb, row.tb, t)
    if taps is not None:
        ratios = _regulator_row(tap_ratios, row.fb, row.tb, t)
        source = "Tap positions"
    else:  # no result: show the setting stored in the case
        taps = pd.Series({ph: getattr(row, f"tap_{ph}", np.nan) for ph in row.phases})
        ratios = pd.Series(
            {ph: getattr(row, f"ratio_{ph}", np.nan) for ph in row.phases}
        )
        source = "Tap positions (case)"
    lines = [f"Regulator {bus_names[row.fb]} → {bus_names[row.tb]}", source]
    for phase in ("a", "b", "c"):
        tap = taps.get(phase, np.nan)
        if pd.isna(tap):
            continue
        ratio = np.nan if ratios is None else ratios.get(phase, np.nan)
        suffix = "" if pd.isna(ratio) else f" (ratio {ratio:.4f})"
        lines.append(f"Phase {phase}: {int(round(tap)):+d}{suffix}")
    return "<br>".join(lines)


def _make_regulator_trace(bus_data, reg_data, reg_taps, tap_ratios, node_size, t):
    """Icon at the middle of each regulator branch; hover shows its taps."""
    if reg_data is None or len(reg_data) == 0:
        return go.Scatter(
            x=[], y=[], mode="markers", showlegend=False, hoverinfo="skip"
        )
    position = bus_data.set_index("id")
    bus_names = position["name"].to_dict()
    xs, ys, texts = [], [], []
    for row in reg_data.itertuples(index=False):
        xs.append((position.at[row.fb, "x"] + position.at[row.tb, "x"]) / 2)
        ys.append((position.at[row.fb, "y"] + position.at[row.tb, "y"]) / 2)
        texts.append(_regulator_hover(row, bus_names, reg_taps, tap_ratios, t))
    return go.Scatter(
        x=xs,
        y=ys,
        mode="markers",
        marker=dict(
            symbol="hexagon",
            size=node_size * 2,
            color="#f59e0b",
            line_width=1,
            line_color="black",
        ),
        text=texts,
        hovertemplate="%{text}<extra></extra>",
        hoverlabel=dict(font=dict(family="Monospace")),
        showlegend=True,
        name="Regulators",
    )


def _process_bus_data(bus_data, v, phase_list, t):
    _v = None
    if v is not None:
        _v = _choose_t(v.copy(), t)
    bus_data["y"] = bus_data.latitude - bus_data.latitude.mean()
    bus_data["x"] = bus_data.longitude - bus_data.longitude.mean()
    bus_data["color"] = "white"
    if bus_data.x.abs().max() > 0:
        bus_data.x = bus_data.x / bus_data.x.abs().max()
    if bus_data.y.abs().max() > 0:
        bus_data.y = bus_data.y / bus_data.y.abs().max()
    if _v is not None:
        _v.index = _v.id - 1
        bus_data.v_a = _v.a if "a" in _v.columns else np.nan
        bus_data.v_b = _v.b if "b" in _v.columns else np.nan
        bus_data.v_c = _v.c if "c" in _v.columns else np.nan
        bus_data["v_s1"] = _v["s1"] if "s1" in _v.columns else np.nan
        bus_data["v_s2"] = _v["s2"] if "s2" in _v.columns else np.nan
        available_phases = [p for p in phase_list + ["s1", "s2"] if p in _v.columns]
        bus_data.color = _v[available_phases].mean(axis=1)
    return bus_data


def _process_branch_data(
    branch_data,
    bus_data,
    s,
    p_flow,
    q_flow,
    phase_list,
    edge_scale,
    edge_min,
    t,
    p_max=None,
    q_max=None,
):
    _s = None
    if s is not None:
        _s = _choose_t(s.copy(), t)
    if s is None and p_flow is not None and q_flow is not None:
        from_bus_map = {
            int(tb): int(fb) for fb, tb in branch_data.loc[:, ["fb", "tb"]].to_numpy()
        }
        _s = p_flow.copy()
        cols_to_drop = [c for c in PHASE_COLUMNS if c in _s.columns]
        _s = _s.drop(cols_to_drop, axis=1)
        for ph in PHASE_COLUMNS:
            if ph in p_flow.columns:
                _s[ph] = p_flow[ph] + 1j * q_flow[ph]
        if "tb" not in _s.columns:
            _s["tb"] = _s["id"]
        if "fb" not in _s.columns:
            _s["fb"] = _s["tb"].map(from_bus_map)
        _s = _choose_t(_s, t)

    branch_data = branch_data.loc[branch_data.status != "OPEN", :]
    branch_data.index = branch_data.tb.to_numpy() - 1
    branch_data["s_a"] = complex(np.nan, np.nan)
    branch_data["s_b"] = complex(np.nan, np.nan)
    branch_data["s_c"] = complex(np.nan, np.nan)
    branch_data["s_s1"] = complex(np.nan, np.nan)
    branch_data["s_s2"] = complex(np.nan, np.nan)
    branch_data["p_abs"] = 1
    branch_data["q_abs"] = 1
    branch_data["p_norm"] = edge_min
    branch_data["q_norm"] = edge_min
    branch_data["p_direction"] = 1
    branch_data["q_direction"] = 1
    branch_data["x0"] = bus_data.loc[branch_data.fb.to_numpy() - 1].x.to_numpy()
    branch_data["x1"] = bus_data.loc[branch_data.tb.to_numpy() - 1].x.to_numpy()
    branch_data["y0"] = bus_data.loc[branch_data.fb.to_numpy() - 1].y.to_numpy()
    branch_data["y1"] = bus_data.loc[branch_data.tb.to_numpy() - 1].y.to_numpy()
    branch_data["x_mid"] = 1 / 2 * (branch_data.x0 + branch_data.x1)
    branch_data["y_mid"] = 1 / 2 * (branch_data.y0 + branch_data.y1)
    if _s is not None:
        _s.index = _s.tb.to_numpy() - 1
        branch_data["s_a"] = _s.a if "a" in _s.columns else complex(np.nan, np.nan)
        branch_data["s_b"] = _s.b if "b" in _s.columns else complex(np.nan, np.nan)
        branch_data["s_c"] = _s.c if "c" in _s.columns else complex(np.nan, np.nan)
        branch_data["s_s1"] = (
            _s["s1"] if "s1" in _s.columns else complex(np.nan, np.nan)
        )
        branch_data["s_s2"] = (
            _s["s2"] if "s2" in _s.columns else complex(np.nan, np.nan)
        )
        available_phases = [p for p in phase_list + ["s1", "s2"] if p in _s.columns]
        p_complex = _s.loc[:, available_phases].sum(axis=1)
        branch_data["p_abs"] = p_complex.map(lambda z: abs(z.real))
        branch_data["q_abs"] = p_complex.map(lambda z: abs(z.imag))
        branch_data["p_direction"] = p_complex.map(lambda z: np.sign(z.real + 1e-6))
        branch_data["q_direction"] = p_complex.map(lambda z: np.sign(z.imag + 1e-6))
        _p_denom = p_max if p_max is not None else branch_data["p_abs"].max()
        _q_denom = q_max if q_max is not None else branch_data["q_abs"].max()
        branch_data["p_norm"] = (
            branch_data["p_abs"].to_numpy() / _p_denom * edge_scale + edge_min
            if _p_denom > 0
            else branch_data["p_norm"]
        )
        branch_data["q_norm"] = (
            branch_data["q_abs"].to_numpy() / _q_denom * edge_scale + edge_min
            if _q_denom > 0
            else branch_data["q_norm"]
        )
    return branch_data


def _process_gen_data(gen_data, p_gen, q_gen, t):
    """Merge generator setpoints from result frames into gen_data.

    Supports multiple phase column formats:
    - Traditional 3-phase: columns a/b/c
    - Split-phase (triplex): columns s1/s2
    - Normalized: columns with phase/value
    """

    if p_gen is not None and p_gen.shape[0] == 0:
        p_gen = None
    if q_gen is not None and q_gen.shape[0] == 0:
        q_gen = None

    if p_gen is not None:
        p_gen = _choose_t(p_gen, t)
    if q_gen is not None:
        q_gen = _choose_t(q_gen, t)

    gen_data.index = gen_data.id.to_numpy() - 1

    def _latest_abc(df):
        if df is None:
            return None
        # If time-series, take the last time step for plotting
        if "t" in df.columns:
            df = df.sort_values(["id", "t"]).groupby("id", as_index=False).tail(1)
        df.index = df.id.to_numpy() - 1
        return df

    p_gen = _latest_abc(p_gen)
    q_gen = _latest_abc(q_gen)

    def _assign_phase_values(gen_data, phase_data, p_or_q, phase_cols):
        """Assign phase power values, handling missing phases gracefully."""
        if phase_data is None:
            return gen_data

        for phase in phase_cols:
            col_name = f"{p_or_q}_{phase}"
            if col_name in gen_data.columns:
                # If phase column exists in phase_data, use it; otherwise use NaN
                if phase in phase_data.columns:
                    try:
                        gen_data[col_name] = phase_data[phase]
                    except (KeyError, ValueError):
                        pass
        return gen_data

    # Determine which phase columns are present in gen_data
    phase_cols_3ph = ["a", "b", "c"]
    phase_cols_split = ["s1", "s2"]

    # Get phase columns that actually exist in gen_data
    p_phase_cols = [
        ph for ph in phase_cols_3ph + phase_cols_split if f"p_{ph}" in gen_data.columns
    ]
    q_phase_cols = [
        ph for ph in phase_cols_3ph + phase_cols_split if f"q_{ph}" in gen_data.columns
    ]

    # Assign values for each phase, skipping if they don't exist in phase_data
    gen_data = _assign_phase_values(gen_data, p_gen, "p", p_phase_cols)
    gen_data = _assign_phase_values(gen_data, q_gen, "q", q_phase_cols)

    return gen_data


def _process_bat_data(bat_data, battery_active_power, soc, t):
    """Merge battery results from PowerFlowResult if available.

    Supports multiple phase column formats (a/b/c, s1/s2, or phase/value normalized).
    """
    # Return early if any required data is None or empty
    if (
        bat_data is None
        or bat_data.shape[0] == 0
        or battery_active_power is None
        or battery_active_power.shape[0] == 0
        or soc is None
        or soc.shape[0] == 0
    ):
        return bat_data

    p_bat = _choose_t(battery_active_power.copy(), t)
    soc_data = _choose_t(soc.copy(), t)

    # Skip processing if DataFrames are empty after time filtering
    if p_bat.shape[0] == 0 or soc_data.shape[0] == 0:
        return bat_data

    # Determine available phase columns
    phase_cols = []
    if "a" in p_bat.columns and "b" in p_bat.columns and "c" in p_bat.columns:
        phase_cols = ["a", "b", "c"]
    elif "s1" in p_bat.columns and "s2" in p_bat.columns:
        phase_cols = ["s1", "s2"]
    else:
        # Normalized format (phase/value) - skip, not supported for plotting yet
        return bat_data

    # Rename power columns with _p suffix before merge to ensure consistency
    try:
        p_bat_renamed = p_bat[["id"] + phase_cols].rename(
            columns={ph: f"{ph}_p" for ph in phase_cols}
        )

        # Merge power data
        bat_data = bat_data.merge(p_bat_renamed, on="id", how="left")

        # Sum multi-phase power
        p_cols = [f"{ph}_p" for ph in phase_cols]
        if all(col in bat_data.columns for col in p_cols):
            bat_data["p"] = bat_data[p_cols].sum(axis=1)
    except (KeyError, ValueError):
        # If column selection fails, skip power merging
        pass

    # Merge SOC data
    try:
        bat_data = bat_data.merge(soc_data[["id", "value"]], on="id", how="left")
        if "value" in bat_data.columns:
            bat_data["soc"] = bat_data["value"]
    except (KeyError, ValueError):
        # If SOC merge fails, skip it
        pass

    return bat_data


def _make_reverse_flow_marker_trace(branch_data, node_size, show_reactive_power):
    if show_reactive_power:
        reverse_list_x = branch_data.loc[
            branch_data.q_direction < 0, "x_mid"
        ].to_numpy()
        reverse_list_y = branch_data.loc[
            branch_data.q_direction < 0, "y_mid"
        ].to_numpy()
    else:
        reverse_list_x = branch_data.loc[
            branch_data.p_direction < 0, "x_mid"
        ].to_numpy()
        reverse_list_y = branch_data.loc[
            branch_data.p_direction < 0, "y_mid"
        ].to_numpy()
    reverse_flow_markers_trace = go.Scatter()
    if not show_reactive_power:
        reverse_flow_markers_trace = go.Scatter(
            x=reverse_list_x,
            y=reverse_list_y,
            mode="markers",
            marker=dict(
                symbol="star-triangle-up",
                size=node_size * 1,
                color="orange",
                line_width=0.5,
                line_color="black",
            ),
            showlegend=True,
            name="Reverse Power Flow",
            hoverinfo="skip",
        )
    return reverse_flow_markers_trace


def _segments(x0, x1) -> np.ndarray:
    """Interleave segment endpoints with NaN gaps: [x0, x1, nan, x0, x1, nan, ...]."""
    gaps = np.full(len(x0), np.nan)
    return np.column_stack([x0, x1, gaps]).ravel()


def _make_edge_traces(branch_data, show_phases, show_reactive_power, max_width):
    """Draw all edges as one line trace per (direction, dash, rounded width).

    Plotly cannot vary width within a trace, so edges are grouped by width
    rounded to whole pixels. The set of traces is fixed (empty groups are kept)
    so every animation frame has the same traces as the base figure.
    """
    width = branch_data.w_norm  # set by _set_line_width
    direction = (
        branch_data.q_direction if show_reactive_power else branch_data.p_direction
    )
    width_level = np.round(width.to_numpy()).clip(1, max_width)
    reverse = direction.to_numpy() < 0
    dotted = np.zeros(len(branch_data), dtype=bool)
    if show_phases.lower() != "abc":
        has_phase = branch_data.phases.astype(str).str.lower().str.contains(show_phases)
        dotted = ~has_phase.to_numpy()

    edge_traces = []
    for is_reverse, color in ((False, "darkblue"), (True, "maroon")):
        for is_dotted, dash in ((False, "solid"), (True, "dot")):
            for level in range(1, max_width + 1):
                mask = (
                    (reverse == is_reverse)
                    & (dotted == is_dotted)
                    & (width_level == level)
                )
                group = branch_data.loc[mask]
                edge_traces.append(
                    go.Scatter(
                        x=_segments(group.x0, group.x1),
                        y=_segments(group.y0, group.y1),
                        mode="lines",
                        line=dict(color=color, width=level, dash=dash),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
    return edge_traces


def _first_row_by(df, key):
    """Map ``df[key]`` to the first row (as a dict) with that key."""
    if df is None or len(df) == 0:
        return {}
    first = df.drop_duplicates(key)
    return dict(zip(first[key], first.to_dict("records")))


def _make_hover_text(branch_data, bus_data, cap_data, gen_data, bat_data=None):
    # Dict lookups keep this linear in the number of buses.
    cap_rows = _first_row_by(cap_data, "id")
    gen_rows = _first_row_by(gen_data, "id")
    bat_rows = _first_row_by(bat_data, "id")
    edge_rows = _first_row_by(branch_data, "tb")
    name_by_id = dict(zip(bus_data.id, bus_data.name))
    text = []
    for bus_row in bus_data.itertuples():
        raw_phases = bus_row.phases.lower()

        # Determine which phases to display for this bus
        is_triplex = "s1" in raw_phases or "s2" in raw_phases
        if is_triplex:
            active_phases = [p for p in ["s1", "s2"] if p in raw_phases]
            primary = str(getattr(bus_row, "primary_phase", "") or "").strip().upper()
            phase_labels = {
                p: f"{primary}-{p.upper()}" if primary else p.upper()
                for p in active_phases
            }
        else:
            active_phases = [p for p in ["a", "b", "c"] if p in raw_phases]
            phase_labels = {p: p.upper() for p in active_phases}

        def _fmt(val, phase):
            """Format a numeric value; show dashes if phase not active."""
            if phase not in active_phases:
                return "  ---  "
            try:
                return f"{float(val):>7.3f}"
            except (TypeError, ValueError):
                return "  NaN  "

        def _row(icon, label, vals_by_phase):
            parts = " ".join(
                _fmt(vals_by_phase.get(p, np.nan), p) for p in active_phases
            )
            return f"{icon} {label:<8} {parts}<br>"

        # Header
        header_labels = "   ".join(f"{phase_labels[p]:>5}" for p in active_phases)
        hover_text = f"<b>  Bus: {bus_row.name:<5}        (p.u.)</b><br>"
        hover_text += f"<b>               {header_labels}</b><br>"

        # Voltages
        if is_triplex:
            v_vals = {
                "s1": getattr(bus_row, "v_s1", np.nan),
                "s2": getattr(bus_row, "v_s2", np.nan),
            }
        else:
            v_vals = {"a": bus_row.v_a, "b": bus_row.v_b, "c": bus_row.v_c}
        hover_text += _row("⚡", "V Mag", v_vals)

        # Loads
        if is_triplex:
            pl_vals = {
                "s1": getattr(bus_row, "pl_s1", np.nan),
                "s2": getattr(bus_row, "pl_s2", np.nan),
            }
            ql_vals = {
                "s1": getattr(bus_row, "ql_s1", np.nan),
                "s2": getattr(bus_row, "ql_s2", np.nan),
            }
        else:
            pl_vals = {"a": bus_row.pl_a, "b": bus_row.pl_b, "c": bus_row.pl_c}
            ql_vals = {"a": bus_row.ql_a, "b": bus_row.ql_b, "c": bus_row.ql_c}
        hover_text += _row("💡", "P Load", pl_vals)
        hover_text += _row("💡", "Q Load", ql_vals)

        # Capacitor (abc buses only)
        if not is_triplex and bus_row.id in cap_rows:
            cap_row = cap_rows[bus_row.id]
            hover_text += _row(
                "🔃", "Q Cap", {ph: cap_row[f"q_{ph}"] for ph in ("a", "b", "c")}
            )

        # Generator
        if bus_row.id in gen_rows:
            gen_row = gen_rows[bus_row.id]
            if is_triplex:
                pg_vals = {
                    "s1": gen_row.get("p_s1", np.nan),
                    "s2": gen_row.get("p_s2", np.nan),
                }
                qg_vals = {
                    "s1": gen_row.get("q_s1", np.nan),
                    "s2": gen_row.get("q_s2", np.nan),
                }
            else:
                pg_vals = {
                    "a": gen_row.get("p_a", np.nan),
                    "b": gen_row.get("p_b", np.nan),
                    "c": gen_row.get("p_c", np.nan),
                }
                qg_vals = {
                    "a": gen_row.get("q_a", np.nan),
                    "b": gen_row.get("q_b", np.nan),
                    "c": gen_row.get("q_c", np.nan),
                }
            hover_text += _row("⚙️", "P Gen", pg_vals)
            hover_text += _row("⚙️", "Q Gen", qg_vals)

        # Battery
        if bus_row.id in bat_rows:
            bat_row = bat_rows[bus_row.id]
            if is_triplex:
                pb_vals = {
                    "s1": bat_row.get("s1_p", bat_row.get("p_s1", 0.0)),
                    "s2": bat_row.get("s2_p", bat_row.get("p_s2", 0.0)),
                }
            else:
                pb_vals = {
                    "a": bat_row.get("a_p", bat_row.get("p_a", 0.0)),
                    "b": bat_row.get("b_p", bat_row.get("p_b", 0.0)),
                    "c": bat_row.get("c_p", bat_row.get("p_c", 0.0)),
                }
            soc_val = bat_row.get("soc", 0.0)
            hover_text += _row("🔋", "P Bat", pb_vals)
            hover_text += f"   SOC     {soc_val * 100:>7.1f}%<br>"

        # Branch flow
        if bus_row.id in edge_rows:
            edge = edge_rows[bus_row.id]
            from_name = name_by_id[edge["fb"]]
            flow_phases = ["s1", "s2"] if is_triplex else ["a", "b", "c"]
            flows = {
                ph: edge.get(f"s_{ph}", complex(np.nan, np.nan)) for ph in flow_phases
            }
            pflow_vals = {ph: np.real(z) for ph, z in flows.items()}
            qflow_vals = {ph: np.imag(z) for ph, z in flows.items()}
            hover_text += "<br>"
            hover_text += f"<b>  {edge['type']}: {from_name} → {bus_row.name}</b><br>"
            hover_text += _row("➡️", "P Flow", pflow_vals)
            hover_text += _row("➡️", "Q Flow", qflow_vals)

        text.append(hover_text)
    return text


def _make_title(show_phases, show_reactive_power, width_quantity=None):
    title = "<b>Network Plot (P.U.)</b>"
    # if _v is not None:
    title = title + "<br>Node color: "
    if show_phases == "abc":
        title = title + "Average voltage magnitude"
    else:
        title = title + f"Phase-{show_phases.upper()} voltage magnitude"
    # if _s is not None:
    title = title + "<br>Line width:"
    if show_phases == "abc":
        title = title + " Total"
    else:
        title = title + f" Phase-{show_phases.upper()}"
    width_quantity = width_quantity or ("q" if show_reactive_power else "p")
    title = title + " " + LINE_WIDTH_LABELS[width_quantity]
    title = title + " (reverse flow in red)."
    return title


def _make_asset_markers(bus_data, cap_data, gen_data, bat_data, node_size):
    # Add substation/input-boundary marker
    substation_buses = bus_data.loc[bus_data.bus_type.isin(SOURCE_BUS_TYPES), :]
    substation_trace = go.Scatter(
        x=substation_buses["x"],
        y=substation_buses["y"],
        mode="markers",
        marker=dict(
            symbol="square",
            size=node_size * 2,
            color="black",
            line_width=1,
            line_color="black",
        ),
        showlegend=True,
        name="Substation",
        hoverinfo="skip",
    )
    # Add generator markers
    gen_buses = bus_data.loc[bus_data.id.isin(gen_data.id), :]
    gen_trace = go.Scatter(
        x=gen_buses["x"],
        y=gen_buses["y"],
        mode="markers",
        marker=dict(
            symbol="circle",
            size=node_size * 2,
            color="white",
            line_width=1,
            line_color="black",
        ),
        showlegend=True,
        name="Generators",
        hoverinfo="skip",
    )
    # Add battery markers
    if bat_data is not None and len(bat_data) > 0:
        bat_buses = bus_data.loc[bus_data.id.isin(bat_data.id), :]
        bat_trace = go.Scatter(
            x=bat_buses["x"],
            y=bat_buses["y"],
            mode="markers",
            marker=dict(
                symbol="square",
                size=node_size * 2,
                color="lightblue",
                line_width=1,
                line_color="black",
            ),
            showlegend=True,
            name="Batteries",
            hoverinfo="skip",
        )
    else:
        bat_trace = go.Scatter(
            x=[],
            y=[],
            mode="markers",
            showlegend=False,
            hoverinfo="skip",
        )
    # Add capacitor markers
    cap_buses = bus_data.loc[bus_data.id.isin(cap_data.id), :]
    cap_trace = go.Scatter(
        x=cap_buses["x"],
        y=cap_buses["y"],
        mode="markers",
        marker=dict(
            symbol="star-diamond",
            size=node_size * 2,
            color="white",
            line_width=1,
            line_color="black",
        ),
        showlegend=True,
        name="Capacitors",
        hoverinfo="skip",
    )
    return cap_trace, gen_trace, bat_trace, substation_trace


def _make_node_trace(bus_data, node_size, v_max, v_min):
    node_trace = go.Scatter(
        x=bus_data["x"],
        y=bus_data["y"],
        mode="markers",
        marker=dict(
            showscale=True,
            cmin=v_min,
            cmax=v_max,
            # colorscale options
            # 'Greys' | 'YlGnBu' | 'Greens' | 'YlOrRd' | 'Bluered' | 'RdBu' |
            # 'Reds' | 'Blues' | 'Picnic' | 'Rainbow' | 'Portland' | 'Jet' |
            # 'Hot' | 'Blackbody' | 'Earth' | 'Electric' | 'Viridis' | 'Aggrnyl'
            colorscale="Viridis",
            reversescale=False,
            size=node_size,
            color=bus_data.color,
            line_width=node_size / 5,
            line_color="black",
            colorbar=dict(
                title=dict(text="V (p.u.)", side="right"),
                thickness=10,
                len=0.7,
                outlinewidth=0,
            ),
        ),
        showlegend=False,
        name="Buses",
        customdata=bus_data["id"],  # lets click handlers identify the bus
        text=bus_data["name"],
        hovertemplate="%{text}<extra></extra>",
        hoverlabel=dict(font=dict(family="Monospace")),
        textposition="top center",
    )
    return node_trace
