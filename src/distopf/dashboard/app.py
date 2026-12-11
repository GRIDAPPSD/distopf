"""Dash dashboard: load a case, run it, and explore the result.

The app is a local, single-user tool, so the loaded case and its latest result
live in a server-side ``DashboardState``. The ``version`` store is bumped
whenever either changes; every view that depends on them listens to it.
"""

from __future__ import annotations

import io
import logging
import re
import tempfile
import threading
import webbrowser
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from dash import (
    ALL,
    Dash,
    Input,
    Output,
    Patch,
    State,
    ctx,
    dcc,
    html,
    no_update,
)
import numpy as np
import plotly.graph_objects as go

from distopf import CASES_DIR
from distopf.api import Case, create_case, formulation_wrappers
from distopf.dashboard.compare import (
    CURRENT_LABEL,
    MAX_PINNED,
    PinnedRun,
    case_label,
    unique_label,
)
from distopf.dashboard.file_dialog import ask_case_path
from distopf.dashboard.figures import (
    SELECTION_TRACE_INDEX,
    bus_positions,
    dashboard_style,
    network_figure,
    time_steps,
)
from distopf.dashboard.layout import (
    CASE_INPUTS,
    OVERRIDE_FIELDS,
    SELECTED_BUS_TAB,
    SUMMARY_TAB,
    build_layout,
    comparison_summary,
    control_code,
    disabled_options,
    line_width_options,
    objective_options,
    pinned_list,
    result_view,
    schedule_info,
    solver_options,
    header_status,
    summary_tables,
)
from distopf.dashboard.units import (
    PER_UNIT,
    PHYSICAL,
    UNIT_OPTIONS,
    can_show_physical,
    relabel_units,
    to_physical_units,
)
from distopf.plot import CURRENT_LINE_WIDTHS, plot_bus_timeseries
from distopf.report import comparison_tabs, report_tabs
from distopf.results import SOURCE_BUS_TYPES, PowerFlowResult
from distopf.solver_support import TARGET_SIZES, parse_target, problem_class

logger = logging.getLogger(__name__)


@dataclass
class DashboardState:
    """The loaded case and the result being displayed.

    After an OPF run, ``opf_result`` holds the raw OPF variables and
    ``exact_results`` caches power flows of its setpoints by solver.
    ``result`` is whichever of those is shown.
    """

    case: Optional[Case] = None
    result: Optional[PowerFlowResult] = None
    opf_result: Optional[PowerFlowResult] = None
    exact_results: dict[str, PowerFlowResult] = field(default_factory=dict)
    bus_xy: dict[int, tuple[float, float]] = field(default_factory=dict)
    # Labels describing the loaded case and the last run, for pinned runs.
    case_label: str = ""
    run_label: str = ""
    view: str = "opf"
    pinned: list[PinnedRun] = field(default_factory=list)
    next_pin_id: int = 0
    baseline: str = CURRENT_LABEL  # reference for comparison differences

    def clear_results(self) -> None:
        self.result, self.opf_result, self.exact_results = None, None, {}

    def current_label(self) -> str:
        """Describe the shown result, e.g. ``ieee13 · lindist/pyomo · ...``."""
        parts: list[str] = [self.case_label or (self.case and self.case.name) or "case"]
        if self.run_label:
            parts.append(self.run_label)
        elif self.result is not None:
            parts.append(f"{self.result.result_type} ({self.result.solver})")
        if self.opf_result is not None and self.view != "opf":
            parts.append(f"exact {self.view.upper()}")
        return " · ".join(parts)

    def pin_current(self, label: Optional[str] = None) -> None:
        """Keep the shown result for comparison (up to ``MAX_PINNED``)."""
        if self.result is None or len(self.pinned) >= MAX_PINNED:
            return
        taken = [CURRENT_LABEL, *[p.label for p in self.pinned]]
        label = unique_label((label or "").strip() or self.current_label(), taken)
        self.pinned.append(PinnedRun(self.next_pin_id, label, self.result))
        self.next_pin_id += 1

    def unpin(self, pin_id: int) -> None:
        self.pinned = [p for p in self.pinned if p.pin_id != pin_id]
        if self.baseline not in self.runs_to_compare():
            self.baseline = CURRENT_LABEL

    def runs_to_compare(self) -> dict[str, PowerFlowResult]:
        """``{"Current": shown result, pin label: pinned result, ...}``."""
        runs: dict[str, PowerFlowResult] = {}
        if self.result is not None:
            runs[CURRENT_LABEL] = self.result
        runs.update({pin.label: pin.result for pin in self.pinned})
        return runs

    def show(self, view: str) -> None:
        """Show the OPF variables (``"opf"``) or the exact ``"fbs"``/``"opendss"``
        power flow of the OPF setpoints, solving it on first use."""
        if self.opf_result is None or self.case is None:
            return
        self.view = view
        if view == "opf":
            self.result = self.opf_result
            return
        if view not in self.exact_results:
            self.exact_results[view] = self.case.run_pf(
                solver=view, opf_result=self.opf_result
            )
        self.result = self.exact_results[view]


# ---------------------------------------------------------------------------
# Actions (plain functions so they can be tested without a server)
# ---------------------------------------------------------------------------


def resolve_case_source(builtin: Optional[str], path: Optional[str]) -> Path:
    """A typed path wins over the built-in case dropdown."""
    if path and path.strip():
        return Path(path.strip())
    if builtin:
        return CASES_DIR / "csv" / builtin
    raise ValueError("Choose a built-in case or enter a path.")


def load_case(
    source: Path,
    start_step: Optional[int] = 0,
    n_steps: Optional[int] = 1,
    modifications: Optional[dict[str, Optional[float]]] = None,
    disable: Optional[list[str]] = None,
    delta_t: Optional[float] = 1,
    start_soc: Optional[float] = None,
) -> Case:
    """Create a case and apply the non-empty ``Case.modify`` arguments.

    ``disable`` names ``create_case`` ignore flags without the prefix, e.g.
    ``["bat", "schedule"]`` -> ``ignore_bat=True, ignore_schedule=True``.
    ``delta_t`` is hours per step. ``start_soc`` (percent) replaces every
    battery's starting state of charge.
    """
    if delta_t is not None and delta_t <= 0:
        raise ValueError("Time resolution must be positive.")
    if start_soc is not None and not 0 <= start_soc <= 100:
        raise ValueError("Starting SOC must be between 0 and 100 %.")
    ignore: dict[str, Any] = {f"ignore_{name}": True for name in disable or []}
    case = create_case(
        source,
        start_step=int(start_step or 0),
        n_steps=int(n_steps or 1),
        delta_t=delta_t or 1,
        **ignore,
    )
    changes: dict[str, Any] = {
        k: v for k, v in (modifications or {}).items() if v is not None
    }
    if changes:
        case.modify(**changes)
    if start_soc is not None and len(case.bat_data) > 0:
        case.bat_data["start_soc"] = start_soc / 100
    return case


def run_case(
    case: Case,
    analysis: str,
    objective: str = "loss_min",
    control_variable: str = "",
    formulation: Optional[str] = None,
    wrapper: Optional[str] = None,
    mi_controls: Optional[list[str]] = None,
    solver: Optional[str] = None,
    pf_solver: str = "fbs",
    target: Optional[str] = None,
    battery_control: Optional[str] = None,
) -> PowerFlowResult:
    """Run OPF (``analysis="opf"``) or power flow (``"pf"``) on ``case``.

    ``control_variable`` ("", "P", "Q" or "PQ") sets every generator's control
    for this run; ``battery_control`` does the same for batteries and keeps the
    case's own values when None. The case itself is not changed.
    ``solver`` is passed to ``run_opf`` only when set, so an empty value keeps
    the wrapper's default. ``pf_solver`` is ``"fbs"`` or ``"opendss"``.
    ``target`` is the text of the Target field, used by target objectives.
    """
    if analysis == "pf":
        return case.run_pf(solver=pf_solver)
    mi_controls = mi_controls or []
    solver_kwargs: dict[str, Any] = {"solver": solver} if solver else {}
    target_value = parse_target(objective, target)
    if target_value is not None:
        solver_kwargs["target"] = target_value
    return case.run_opf(
        objective,
        gen_control=control_variable,
        bat_control=battery_control,
        control_capacitors="capacitors" in mi_controls,
        control_regulators="regulators" in mi_controls,
        formulation=formulation,
        wrapper=wrapper,
        **solver_kwargs,
    )


# bus_data columns, and bus types (None = all buses), that each
# Case.modify override replaces; mirrors distopf.api.modify_case.
_OVERRIDE_TARGETS: dict[str, tuple[list[str], Optional[list[str]]]] = {
    "v_min": (["v_min"], None),
    "v_max": (["v_max"], None),
    "v_swing": (["v_a", "v_b", "v_c"], list(SOURCE_BUS_TYPES)),
    "cvr_p": (["cvr_p"], None),
    "cvr_q": (["cvr_q"], None),
}


def override_note(case: Optional[Case], parameter: str) -> tuple[str, str, str]:
    """``(text, css class, tooltip)`` describing the case value an override replaces.

    Uniform values are shown as ``case: 0.6``. Values that differ between buses
    (or swing phases) get a warning, since entering a value replaces them all.
    """
    if case is None:
        return "", "note", ""
    columns, bus_types = _OVERRIDE_TARGETS[parameter]
    bus_data = case.bus_data
    if bus_types is not None:
        bus_data = bus_data.loc[bus_data.bus_type.isin(bus_types)]
    present = [c for c in columns if c in bus_data.columns]
    values = bus_data[present].to_numpy(dtype=float).ravel()
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return "case: n/a", "note", ""
    low, high = values.min(), values.max()
    if np.isclose(low, high):
        return f"case: {low:g}", "note", ""
    tooltip = "The case has different values; a value here replaces all of them."
    return f"⚠ mixed {low:g}–{high:g}", "note warning", tooltip


def _error_note(text: str) -> html.Span:
    return html.Span(text, className="error")


def short_error(error: Exception) -> str:
    """One short line for an exception; the full text goes to the log."""
    text = str(error).strip()
    if "infeasible" in text.lower():
        return "Infeasible"
    first_line = text.splitlines()[0] if text else type(error).__name__
    return first_line if len(first_line) <= 70 else first_line[:67] + "..."


def failure_note(result: PowerFlowResult) -> str:
    """Minimal note for a run that did not converge."""
    condition = f"{result.termination_condition} {result.solver_status}".lower()
    return "Infeasible" if "infeasible" in condition else "Did not converge"


def _clock_label(step: int, delta_t: float) -> str:
    """``HH:MM`` for a time step (hours may pass 24 on long runs)."""
    minutes = round(step * delta_t * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def result_archive(result: PowerFlowResult) -> bytes:
    """Zip of ``result.save()``: result tables, metrics and the input case."""
    buffer = io.BytesIO()
    with tempfile.TemporaryDirectory() as folder:
        result.save(folder)
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(Path(folder).rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(folder))
    return buffer.getvalue()


def start_soc_note(case: Optional[Case]) -> str:
    """The case's starting SOC in percent, e.g. ``case: 50``."""
    if case is None or len(case.bat_data) == 0 or "start_soc" not in case.bat_data:
        return ""
    values = case.bat_data["start_soc"].astype(float) * 100
    low, high = values.min(), values.max()
    return f"case: {low:g}" if np.isclose(low, high) else f"case: {low:g}-{high:g}"


def display_units(result: Optional[PowerFlowResult], units: str) -> str:
    """The requested units, or per-unit when ``result`` cannot be converted."""
    return PHYSICAL if units == PHYSICAL and can_show_physical(result) else PER_UNIT


def _display(result: PowerFlowResult, units: str) -> PowerFlowResult:
    return (
        to_physical_units(result)
        if display_units(result, units) == PHYSICAL
        else result
    )


def _run_message(result: PowerFlowResult) -> str:
    if result.result_type == "opf":
        parts = [
            f"{result.solver}: {result.termination_condition or result.solver_status}"
        ]
    else:  # a power flow has no solver status
        parts = [result.solver]
    if result.objective_value is not None:
        parts.append(f"objective {result.objective_value:.6g}")
    if result.solve_time is not None:
        parts.append(f"{result.solve_time:.2f} s")
    return ", ".join(parts)


_VIEW_LABELS = {
    "opf": "OPF variables",
    "fbs": "Exact FBS power flow of the OPF setpoints",
    "opendss": "Exact OpenDSS power flow of the OPF setpoints",
}


def _network_run_choice(state: DashboardState, run_shown: Optional[str]):
    """``(options, value, style)`` for the network's run picker; hidden unless
    runs are pinned, and reset to Current when the chosen run is gone."""
    runs = list(state.runs_to_compare())
    if len(runs) < 2:
        return runs, CURRENT_LABEL, {"display": "none"}
    return runs, run_shown if run_shown in runs else CURRENT_LABEL, {}


def _selection_inputs(tab: str, comparing: bool) -> set[str]:
    """Bus/time inputs a tab's content depends on."""
    if tab == SELECTED_BUS_TAB:
        return {"bus-select", "time-step"}
    if comparing and tab in ("Voltages", "Power Flows"):
        return {"time-step"}  # comparison profiles are drawn at the slider's step
    return set()


def _unit_options(result: Optional[PowerFlowResult]) -> list[dict]:
    """Units toggle choices; physical units are greyed out when unavailable."""
    available = result is None or can_show_physical(result)
    return [
        {**option, "disabled": option["value"] == PHYSICAL and not available}
        for option in UNIT_OPTIONS
    ]


def _slider_marks(steps: list[int], delta_t: float) -> dict[int, str]:
    stride = max(1, len(steps) // 12)
    return {t: _clock_label(t, delta_t) for t in steps[::stride]}


def _message_figure(text: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=text, showarrow=False, font=dict(size=16))
    fig.update_layout(xaxis_visible=False, yaxis_visible=False, plot_bgcolor="white")
    return fig


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


def create_app(
    case: Optional[Case] = None, result: Optional[PowerFlowResult] = None
) -> Dash:
    """Build the dashboard app, optionally preloaded with a case and result."""
    if result is not None and case is None:
        case = result.case
    state = DashboardState(case=case, result=result)
    if case is not None:
        state.case_label = case.name or "case"
    app = Dash(
        __name__,
        title="DistOPF Dashboard",
        assets_folder=str(Path(__file__).parent / "assets"),
    )
    app.layout = build_layout(case, initial_version=1 if case is not None else 0)
    app.state = state  # type: ignore[attr-defined]  # for tests and notebooks

    @app.callback(
        Output("case-dirty", "data"),
        [Input(component_id, prop) for component_id, prop in CASE_INPUTS],
        prevent_initial_call=True,
    )
    def mark_case_dirty(*_values):
        return True  # the form no longer matches the loaded case

    @app.callback(
        Output("case-path", "data"),
        Output("case-builtin", "value"),
        Output("status", "children", allow_duplicate=True),
        Input("browse-folder", "n_clicks"),
        Input("browse-file", "n_clicks"),
        Input("clear-path", "n_clicks"),
        Input("case-builtin", "value"),
        State("case-path", "data"),
        prevent_initial_call=True,
    )
    def choose_case_source(_folder, _file, _clear, builtin, path):
        """A browsed path and the built-in case are alternatives: choosing one
        clears the other, so it is always clear which one Load uses."""
        trigger = ctx.triggered_id
        if trigger == "case-builtin":
            if builtin is None or path is None:
                return no_update, no_update, no_update
            return None, no_update, no_update
        if trigger == "clear-path":
            return None, no_update, no_update
        # UI boundary: e.g. a remote server without a display cannot show it.
        try:
            chosen = ask_case_path("folder" if trigger == "browse-folder" else "file")
        except RuntimeError as exc:
            return no_update, no_update, html.Span(str(exc), className="error")
        if chosen is None:
            return no_update, no_update, no_update  # dialog cancelled
        return chosen, None, f"Chosen: {chosen}. Press Load case or Run."

    @app.callback(
        Output("case-path-display", "children"),
        Output("case-path-display", "title"),
        Output("clear-path", "style"),
        Input("case-path", "data"),
    )
    def show_case_path(path):
        if not path:
            return "No file chosen", "", {"display": "none"}
        return Path(path).name, path, {}

    @app.callback(
        Output("wrapper", "options"),
        Output("wrapper", "value"),
        Input("formulation", "value"),
    )
    def update_wrappers(formulation):
        wrappers = formulation_wrappers()[formulation]
        return wrappers, wrappers[0]

    @app.callback(
        Output("solver", "options"),
        Output("solver", "value"),
        Output("solver-note", "children"),
        Output("solver-note", "className"),
        Input("wrapper", "value"),
        Input("formulation", "value"),
        Input("objective", "value"),
        Input("mi-controls", "value"),
        State("solver", "value"),
    )
    def update_solvers(wrapper, formulation, objective, mi_controls, current):
        problem = problem_class(formulation, objective, mi_controls, wrapper)
        options = solver_options(wrapper, problem)
        usable = [o["value"] for o in options if not o.get("disabled")]
        if not usable:
            note = f"Problem type {problem}: no installed solver supports it."
            return options, current, note, "note warning"
        value = current if current in usable else usable[0]
        return options, value, f"Problem type: {problem}", "note"

    @app.callback(
        Output("objective", "options"),
        Output("objective", "value"),
        Input("wrapper", "value"),
        State("objective", "value"),
    )
    def update_objectives(wrapper, current):
        options = objective_options(wrapper)
        names = [o["value"] for o in options]
        return options, current if current in names else names[0]

    @app.callback(
        Output("target-field", "style"),
        Output("target-note", "children"),
        Input("objective", "value"),
    )
    def show_target_field(objective):
        size = TARGET_SIZES.get(objective)
        if size is None:
            return {"display": "none"}, ""
        note = "One value." if size == 1 else "Three values: phases a, b, c."
        return {}, note

    @app.callback(
        Output("opf-options", "style"),
        Output("pf-options", "style"),
        Input("analysis", "value"),
    )
    def show_analysis_options(analysis):
        hidden = {"display": "none"}
        return (hidden, {}) if analysis == "pf" else ({}, hidden)

    @app.callback(
        Output("n-steps", "value"),
        Output("end-step", "value"),
        Input("start-step", "value"),
        Input("n-steps", "value"),
        Input("end-step", "value"),
        prevent_initial_call=True,
    )
    def link_step_fields(start_step, n_steps, end_step):
        """Steps and End step describe one window: editing either sets the other
        (End step is the last step included)."""
        start_step = int(start_step or 0)
        if ctx.triggered_id == "end-step":
            if end_step is None:
                return no_update, no_update
            n_steps = max(1, int(end_step) - start_step + 1)
            return n_steps, start_step + n_steps - 1
        if not n_steps:
            return no_update, no_update
        return no_update, start_step + int(n_steps) - 1

    @app.callback(
        Output("start-soc-field", "style"),
        Input("case-enable", "value"),
    )
    def show_start_soc(enabled):
        return {} if "bat" in (enabled or []) else {"display": "none"}

    @app.callback(
        Output("start-soc-note", "children"),
        Input("version", "data"),
    )
    def show_start_soc_note(_version):
        return start_soc_note(state.case)

    @app.callback(
        Output("schedule-info", "children"),
        Input("version", "data"),
    )
    def show_schedule_info(_version):
        return schedule_info(state.case)

    @app.callback(
        Output("exact-method-field", "style"),
        Input("show-exact", "value"),
    )
    def show_exact_method(show_exact):
        return {} if show_exact else {"display": "none"}

    @app.callback(
        Output("version", "data"),
        Output("status", "children"),
        Output("case-dirty", "data", allow_duplicate=True),
        Input("load-button", "n_clicks"),
        Input("run-button", "n_clicks"),
        State("case-builtin", "value"),
        State("case-path", "data"),
        State("start-step", "value"),
        State("n-steps", "value"),
        State("delta-t", "value"),
        State("load-mult", "value"),
        State("gen-mult", "value"),
        State("v-min", "value"),
        State("v-max", "value"),
        State("v-swing", "value"),
        State("cvr-p", "value"),
        State("cvr-q", "value"),
        State("case-enable", "value"),
        State("start-soc", "value"),
        State("analysis", "value"),
        State("objective", "value"),
        State("gen-control", "value"),
        State("bat-control", "value"),
        State("formulation", "value"),
        State("wrapper", "value"),
        State("mi-controls", "value"),
        State("solver", "value"),
        State("pf-solver", "value"),
        State("show-exact", "value"),
        State("exact-method", "value"),
        State("target", "value"),
        State("version", "data"),
        State("case-dirty", "data"),
        prevent_initial_call=True,
    )
    def load_or_run(
        _load_clicks,
        _run_clicks,
        builtin,
        path,
        start_step,
        n_steps,
        delta_t,
        load_mult,
        gen_mult,
        v_min,
        v_max,
        v_swing,
        cvr_p,
        cvr_q,
        enabled,
        start_soc,
        analysis,
        objective,
        gen_control,
        bat_control,
        formulation,
        wrapper,
        mi_controls,
        solver,
        pf_solver,
        show_exact,
        exact_method,
        target,
        version,
        case_dirty,
    ):
        messages = []
        # This is the UI boundary: report any failure instead of crashing the app.
        # The page gets a short note; the full error goes to the log.
        try:
            # Run reloads the case when its form fields changed since the last load.
            if ctx.triggered_id == "load-button" or case_dirty or state.case is None:
                modifications = dict(
                    load_mult=load_mult,
                    gen_mult=gen_mult,
                    v_min=v_min,
                    v_max=v_max,
                    v_swing=v_swing,
                    cvr_p=cvr_p,
                    cvr_q=cvr_q,
                )
                disable = disabled_options(enabled)
                state.case = load_case(
                    resolve_case_source(builtin, path),
                    start_step,
                    n_steps,
                    modifications,
                    disable,
                    delta_t,
                    start_soc,
                )
                labelled = {**modifications, "start_soc": start_soc}
                state.case_label = case_label(state.case, labelled, disable)
                state.run_label = ""
                state.clear_results()
                case_dirty = False
                messages.append(
                    f"Loaded {state.case.name} ({state.case.n_steps} steps)."
                )
            if ctx.triggered_id == "run-button":
                result = run_case(
                    state.case,
                    analysis,
                    objective,
                    control_code(gen_control),
                    formulation,
                    wrapper,
                    mi_controls,
                    solver,
                    pf_solver,
                    target,
                    battery_control=control_code(bat_control),
                )
                state.clear_results()
                state.result = result
                state.view = "opf"
                state.run_label = result.run_label
                if not result.converged:
                    return version + 1, _error_note(failure_note(result)), case_dirty
                messages.append(_run_message(result))
                if analysis == "opf":
                    state.opf_result = result
                    view = result_view(show_exact, exact_method)
                    if view != "opf":
                        state.show(view)
                        messages.append(f"Exact {_run_message(state.result)}")
        except Exception as exc:
            logger.exception("Dashboard load/run failed")
            return version + 1, _error_note(short_error(exc)), case_dirty
        return version + 1, " ".join(messages), case_dirty

    @app.callback(
        Output("version", "data", allow_duplicate=True),
        Output("status", "children", allow_duplicate=True),
        Input("show-exact", "value"),
        Input("exact-method", "value"),
        State("version", "data"),
        prevent_initial_call=True,
    )
    def switch_result_view(show_exact, exact_method, version):
        view = result_view(show_exact, exact_method)
        if state.opf_result is None:
            return no_update, no_update  # nothing to switch until an OPF has run
        # UI boundary: e.g. OpenDSS can fail on a case it cannot represent.
        try:
            state.show(view)
        except Exception as exc:
            logger.exception("Exact power flow (%s) failed", view)
            return no_update, _error_note(short_error(exc))
        return version + 1, f"Showing {_VIEW_LABELS[view].lower()}."

    @app.callback(
        Output("version", "data", allow_duplicate=True),
        Output("pin-label", "value"),
        Input("pin-button", "n_clicks"),
        Input({"type": "unpin", "index": ALL}, "n_clicks"),
        State("pin-label", "value"),
        State("version", "data"),
        prevent_initial_call=True,
    )
    def update_pins(_pin_clicks, _unpin_clicks, label, version):
        trigger = ctx.triggered_id
        if trigger == "pin-button":
            state.pin_current(label)
            return version + 1, ""
        # Re-rendered remove buttons also fire with n_clicks=None; ignore those.
        if isinstance(trigger, dict) and ctx.triggered[0]["value"]:
            state.unpin(trigger["index"])
            return version + 1, no_update
        return no_update, no_update

    @app.callback(
        Output("download", "data"),
        Input("download-current", "n_clicks"),
        Input({"type": "download-pin", "index": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def download_results(_current_clicks, _pin_clicks):
        trigger = ctx.triggered_id
        if trigger == "download-current":
            result, label = state.result, state.current_label()
        elif isinstance(trigger, dict) and ctx.triggered[0]["value"]:
            pin = next((p for p in state.pinned if p.pin_id == trigger["index"]), None)
            result, label = (pin.result, pin.label) if pin else (None, "")
        else:  # re-rendered buttons also fire with n_clicks=None
            return no_update
        if result is None:
            return no_update
        archive = result_archive(result)
        name = re.sub(r"[^\w.-]+", "_", label).strip("_") or "results"
        return dcc.send_bytes(lambda buffer: buffer.write(archive), f"{name}.zip")

    @app.callback(
        Output("time-step", "min"),
        Output("time-step", "max"),
        Output("time-step", "marks"),
        Output("time-step", "value"),
        Output("time-step-container", "style"),
        Output("bus-select", "options"),
        Output("result-tabs", "children"),
        Output("result-tabs", "value"),
        Output("header-status", "children"),
        Output("header-status", "className"),
        Output("pinned-list", "children"),
        Output("pin-button", "disabled"),
        Output("flow-type", "options"),
        Output("network-run", "options"),
        Output("network-run", "value"),
        Output("network-run-field", "style"),
        Output("download-current", "disabled"),
        Output("units", "options"),
        Output("units", "value"),
        Input("version", "data"),
        State("result-tabs", "value"),
        State("show-exact", "value"),
        State("exact-method", "value"),
        State("network-run", "value"),
        State("units", "value"),
    )
    def refresh_views(
        _version, current_tab, show_exact, exact_method, run_shown, units
    ):
        view = result_view(show_exact, exact_method)
        delta_t = state.case.delta_t if state.case is not None else 1
        steps = time_steps(state.result)
        slider_style = {} if len(steps) > 1 else {"display": "none"}
        first, last = (steps[0], steps[-1]) if steps else (0, 0)

        bus_options = []
        if state.case is not None:
            bus_data = state.case.bus_data
            bus_options = [
                {"label": str(name), "value": int(bus_id)}
                for bus_id, name in zip(bus_data.id, bus_data.name)
            ]

        tab_names = [SUMMARY_TAB, SELECTED_BUS_TAB]
        if state.result is not None:
            tab_names += [n for n in report_tabs(state.result) if n != "Network"]
        tabs = [
            dcc.Tab(
                label=name,
                value=name,
                className="tab",
                selected_className="tab--selected",
            )
            for name in tab_names
        ]
        tab = current_tab if current_tab in tab_names else SUMMARY_TAB

        return (
            first,
            last,
            _slider_marks(steps, delta_t),
            first,
            slider_style,
            bus_options,
            tabs,
            tab,
            *header_status(state.case, state.result, _shown_view_label(view)),
            pinned_list(state.pinned),
            state.result is None or len(state.pinned) >= MAX_PINNED,
            line_width_options(state.result),
            *_network_run_choice(state, run_shown),
            state.result is None,
            _unit_options(state.result),
            display_units(state.result, units) if state.result is not None else units,
        )

    @app.callback(
        [
            Output(f"{field}-note", prop)
            for field in OVERRIDE_FIELDS
            for prop in ("children", "className", "title")
        ],
        Input("version", "data"),
    )
    def show_override_notes(_version):
        notes = [override_note(state.case, arg) for arg in OVERRIDE_FIELDS.values()]
        return [part for note in notes for part in note]

    @app.callback(
        Output("version", "data", allow_duplicate=True),
        Input({"type": "baseline-select", "index": ALL}, "value"),
        State("version", "data"),
        prevent_initial_call=True,
    )
    def choose_baseline(values, version):
        chosen = values[0] if values else None
        if chosen is None or chosen == state.baseline:
            return no_update  # the picker re-rendering, not a new choice
        state.baseline = chosen
        return version + 1

    @app.callback(
        Output("network", "figure"),
        Input("version", "data"),
        Input("time-step", "value"),
        Input("show-phases", "value"),
        Input("flow-type", "value"),
        Input("network-run", "value"),
        State("bus-select", "value"),
    )
    def draw_network(_version, t, show_phases, flow_type, run_shown, bus_id):
        if state.case is None:
            return _message_figure("Load a case to see the network")
        result = state.runs_to_compare().get(run_shown or CURRENT_LABEL, state.result)
        case = result.case if result is not None and result.case else state.case
        t = t if len(time_steps(result)) > 1 else None
        has_currents = result is not None and result.currents is not None
        if flow_type in CURRENT_LINE_WIDTHS and not has_currents:
            flow_type = "p"  # the shown result has no currents
        fig = network_figure(
            case,
            result,
            t=t,
            show_phases=show_phases,
            line_width=flow_type,
        )
        state.bus_xy = bus_positions(fig)
        if bus_id in state.bus_xy:
            x, y = state.bus_xy[bus_id]
            fig.data[SELECTION_TRACE_INDEX].update(x=[x], y=[y])
        return fig

    @app.callback(
        Output("bus-select", "value"),
        Input("network", "clickData"),
        prevent_initial_call=True,
    )
    def select_clicked_bus(click_data):
        points = (click_data or {}).get("points", [])
        if not points or "customdata" not in points[0]:
            return no_update
        return int(points[0]["customdata"])

    @app.callback(
        Output("network", "figure", allow_duplicate=True),
        Output("result-tabs", "value", allow_duplicate=True),
        Input("bus-select", "value"),
        State("result-tabs", "value"),
        prevent_initial_call=True,
    )
    def show_selected_bus(bus_id, _current_tab):
        # Patch only the ring so large networks are not redrawn on every click.
        x, y = state.bus_xy.get(bus_id, (None, None))
        patch = Patch()
        patch["data"][SELECTION_TRACE_INDEX]["x"] = [x]
        patch["data"][SELECTION_TRACE_INDEX]["y"] = [y]
        return patch, SELECTED_BUS_TAB if bus_id is not None else no_update

    @app.callback(
        Output("tab-content", "children"),
        Input("result-tabs", "value"),
        Input("bus-select", "value"),
        Input("time-step", "value"),
        Input("version", "data"),
        Input("units", "value"),
        State("show-exact", "value"),
        State("exact-method", "value"),
    )
    def render_tab(tab, bus_id, t, _version, units, show_exact, exact_method):
        view = result_view(show_exact, exact_method)
        # Several inputs can change in one call (e.g. on page load), so skip only
        # when the bus/time selection is all that changed and this tab ignores it.
        comparing = state.result is not None and bool(state.pinned)
        changed = set(ctx.triggered_prop_ids.values())
        if changed and changed <= {"bus-select", "time-step"}:
            if not changed & _selection_inputs(tab, comparing):
                return no_update
        if tab == SUMMARY_TAB:
            if state.case is None:
                return html.P("Load a case to get started.", className="hint")
            if comparing:
                return comparison_summary(
                    state.case,
                    state.current_label(),
                    state.runs_to_compare(),
                    state.baseline,
                )
            shown_units = display_units(state.result, units)
            shown = state.result and _display(state.result, shown_units)
            tables = summary_tables(state.case, shown, shown_units)
            label = _shown_view_label(view)
            banner = [html.P(f"Showing: {label}.", className="banner")] if label else []
            return html.Div([*banner, html.Div(tables, className="tables")])
        if state.result is None:
            return html.P("Run the case to see results.", className="hint")
        shown_units = display_units(state.result, units)
        shown = _display(state.result, shown_units)
        runs = {k: _display(r, units) for k, r in state.runs_to_compare().items()}

        def styled(fig: go.Figure) -> go.Figure:
            return dashboard_style(
                relabel_units(fig) if shown_units == PHYSICAL else fig
            )

        if tab == SELECTED_BUS_TAB:
            if bus_id is None:
                return html.P("Click a bus on the network.", className="hint")
            figure = plot_bus_timeseries(runs if comparing else shown, bus_id, t)
            return dcc.Graph(figure=styled(figure))
        if tab not in report_tabs(shown):
            return no_update
        # UI boundary: show a plotting failure in the tab instead of a blank 500.
        try:
            if comparing:
                t = t if len(time_steps(state.result)) > 1 else None
                tabs = comparison_tabs(runs, state.baseline, t, primary=CURRENT_LABEL)
                figures = tabs[tab]() if tab in tabs else []
            else:
                figures = report_tabs(shown)[tab]()
        except Exception as exc:
            logger.exception("Dashboard could not draw the %s tab", tab)
            return html.P(f"Could not draw {tab}: {exc}", className="error hint")
        return [dcc.Graph(figure=styled(fig)) for fig in figures]

    def _shown_view_label(view: str) -> Optional[str]:
        """Label for an exact power flow view, None when showing plain results."""
        if state.opf_result is None or state.result is state.opf_result:
            return None
        return _VIEW_LABELS[view]

    return app


def run_dashboard(
    case: Optional[Case] = None,
    result: Optional[PowerFlowResult] = None,
    host: str = "127.0.0.1",
    port: int = 8050,
    open_browser: bool = True,
    **run_kwargs: Any,
) -> None:
    """Start the dashboard server (blocks until stopped).

    Parameters
    ----------
    case, result : optional
        Preload a case and/or result. ``result.case`` is used when only a
        result is given.
    host, port : str, int
        Address to serve on.
    open_browser : bool
        Open the dashboard in the default browser once the server starts.
    **run_kwargs
        Passed to ``Dash.run`` (e.g. ``debug=True``, ``jupyter_mode="tab"``).
    """
    app = create_app(case, result)
    if open_browser:
        url = f"http://{host}:{port}/"
        threading.Timer(1.0, webbrowser.open, args=[url]).start()
    # The reloader would restart the process and lose the preloaded case/result.
    app.run(host=host, port=port, use_reloader=False, **run_kwargs)
