"""Dash dashboard: load a case, run it, and explore the result.

The app is a local, single-user tool, so the loaded case and its latest result
live in a server-side ``DashboardState``. The ``version`` store is bumped
whenever either changes; every view that depends on them listens to it.
"""

from __future__ import annotations

import io
import logging
import re
import socket
import tempfile
import threading
import webbrowser
import zipfile
from dataclasses import dataclass, field
from functools import partial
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
from distopf.api import Case, create_case
from distopf.dashboard.compare import (
    MAX_LEGEND_NAME,
    MAX_RUNS,
    Run,
    case_label,
    unique_label,
)
from distopf.dashboard.file_dialog import ask_case_path
from distopf.dashboard.cancellable import RunCancelled, run_in_subprocess
from distopf.dashboard.solver_log import SolverLog
from distopf.dashboard.figures import (
    bus_positions,
    dashboard_style,
    network_figure,
    selection_trace_index,
    time_steps,
)
from distopf.dashboard.layout import (
    CASE_INPUTS,
    DEFAULT_SOLVER,
    OVERRIDE_FIELDS,
    SELECTED_BUS_TAB,
    SOLVER_LOG_TAB,
    SUMMARY_TAB,
    TIMESERIES_TAB,
    BACKEND_LABELS,
    FORMULATION_LABELS,
    backend_options,
    build_layout,
    comparison_summary,
    control_code,
    control_rows,
    dashboard_formulations,
    default_solver,
    disabled_options,
    line_width_options,
    objective_options,
    run_chips,
    result_view,
    schedule_info,
    solver_label,
    solver_options,
    header_status,
    summary_content,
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
from distopf.report import clock_label, comparison_tabs, loss_percent, report_tabs
from distopf.results import SOURCE_BUS_TYPES, PowerFlowResult
from distopf.solver_support import TARGET_SIZES, parse_target, problem_class

logger = logging.getLogger(__name__)


@dataclass
class DashboardState:
    """The loaded case, the kept runs and the result being displayed.

    ``result``, ``opf_result``, ``exact_results``, ``view``, ``run_info`` and
    ``run_label`` belong to the active run (``active_id``). After an OPF run,
    ``opf_result`` holds the raw OPF variables and ``exact_results`` caches power
    flows of its setpoints by solver; ``result`` is whichever of those is shown.
    Runs in ``compared_ids`` are shown next to the active one.
    """

    case: Optional[Case] = None
    result: Optional[PowerFlowResult] = None
    opf_result: Optional[PowerFlowResult] = None
    exact_results: dict[str, PowerFlowResult] = field(default_factory=dict)
    bus_xy: dict[int, tuple[float, float]] = field(default_factory=dict)
    # Labels describing the loaded case and the last run, for run labels.
    case_label: str = ""
    run_label: str = ""
    view: str = "opf"
    runs: list[Run] = field(default_factory=list)  # kept runs, oldest first
    active_id: Optional[int] = None  # the kept run whose fields are in ``result`` etc.
    compared_ids: list[int] = field(
        default_factory=list
    )  # shown next to the active run
    baseline_choice: Optional[str] = None  # run name that differences are taken from
    compare_views: bool = False  # show the OPF and its exact power flow together
    next_run_id: int = 0
    solver_log: SolverLog = field(default_factory=SolverLog)
    # Backend, formulation and objective name of the last OPF run (see ``run_info``).
    run_info: dict[str, str] = field(default_factory=dict)
    # "infeasible" or "failed" when the last load/run raised; details are in the log.
    run_failure: str = ""
    open_log_tab: bool = False  # show the Solver log tab on the next refresh
    ring_index: int = 0  # trace index of the selected-bus ring in the network
    busy: bool = False  # a load/run is in progress; further requests are ignored
    cancel_requested: threading.Event = field(default_factory=threading.Event)

    def clear_results(self) -> None:
        """Show nothing (a case was loaded); the kept runs stay."""
        self.result, self.opf_result, self.exact_results = None, None, {}
        self.run_info = {}
        self.active_id = None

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

    # -- kept runs ---------------------------------------------------------

    def get_run(self, run_id: Optional[int]) -> Optional[Run]:
        return next((r for r in self.runs if r.run_id == run_id), None)

    def add_run(
        self, name: str = "", replace_id: Optional[int] = None
    ) -> Optional[str]:
        """Keep the shown result as a new run and make it the active one.

        ``name`` labels the run (default: describe the case and settings).
        ``replace_id`` removes that run first; the new run keeps its label unless
        a name is given. Returns the label of the run dropped to stay within
        ``MAX_RUNS``, if any.
        """
        replaced = self.get_run(replace_id)
        if replaced is not None:
            self._forget(replaced.run_id)
        base = (name or "").strip() or (replaced.label if replaced else "")
        label = unique_label(base or self.current_label(), [r.label for r in self.runs])
        run = Run(
            self.next_run_id,
            label,
            self.result,
            self.opf_result,
            self.exact_results,
            self.view,
            self.run_info,
            self.run_label,
        )
        self.next_run_id += 1
        self.runs.append(run)
        self.active_id = run.run_id
        if len(self.runs) <= MAX_RUNS:
            return None
        oldest = next(r for r in self.runs if r.run_id != self.active_id)
        self.close_run(oldest.run_id)
        return oldest.label

    def activate(self, run_id: int) -> None:
        """Show a kept run (it leaves the comparison: it is the shown one now)."""
        run = self.get_run(run_id)
        if run is None or run_id == self.active_id:
            return
        self.result, self.opf_result = run.result, run.opf_result
        self.exact_results, self.view = run.exact_results, run.view
        self.run_info, self.run_label = run.run_info, run.run_label
        self.active_id = run_id
        if run_id in self.compared_ids:
            self.compared_ids.remove(run_id)

    def _forget(self, run_id: int) -> None:
        """Remove a kept run (not what is shown, even if it is that run's)."""
        self.runs = [r for r in self.runs if r.run_id != run_id]
        if run_id in self.compared_ids:
            self.compared_ids.remove(run_id)

    def close_run(self, run_id: int) -> None:
        self._forget(run_id)
        if run_id == self.active_id:
            self.clear_results()

    def set_compared(self, run_id: int, compared: bool) -> None:
        """Show (or stop showing) a kept run next to the active one."""
        if self.get_run(run_id) is None or run_id == self.active_id:
            return
        if compared and run_id not in self.compared_ids:
            self.compared_ids.append(run_id)
        elif not compared and run_id in self.compared_ids:
            self.compared_ids.remove(run_id)

    def _compared_runs(self) -> list[Run]:
        """The active run followed by the runs ticked for comparison."""
        ids = [] if self.active_id is None else [self.active_id, *self.compared_ids]
        return [run for run in map(self.get_run, ids) if run is not None]

    @staticmethod
    def _exact_suffix(run: Run) -> str:
        return f" · exact {run.view.upper()}" if run.view != "opf" else ""

    def run_full_label(self, run: Run) -> str:
        """The run's label, plus the exact power flow it is showing (if any)."""
        return run.label + self._exact_suffix(run)

    def run_display_label(self, run: Run) -> str:
        """Name of the run in plot legends and comparison tables: its label, or
        ``Run N`` when the label is too long (it would squeeze the plot)."""
        return self._short_name(run) + self._exact_suffix(run)

    @staticmethod
    def _short_name(run: Run) -> str:
        return (
            run.label if len(run.label) <= MAX_LEGEND_NAME else f"Run {run.run_id + 1}"
        )

    def _showing_both_views(self) -> bool:
        """True while the active run is shown as its OPF next to its exact power flow."""
        return (
            self.compare_views
            and self.active_id is not None
            and self.opf_result is not None
            and self.view != "opf"
        )

    def _entries(self) -> list[tuple[str, str, PowerFlowResult]]:
        """``(legend name, full label, result)``: the shown run, then the compared
        runs. With both views on, the shown run is its exact power flow followed
        by its OPF."""
        entries = []
        for run in self._compared_runs():
            if run.run_id != self.active_id:
                entries.append(
                    (self.run_display_label(run), self.run_full_label(run), run.result)
                )
            elif self._showing_both_views():
                exact = self._exact_suffix(run)
                entries.append(
                    (self._short_name(run) + exact, run.label + exact, self.result)
                )
                entries.append(
                    (
                        self._short_name(run) + " · OPF",
                        run.label + " · OPF",
                        self.opf_result,
                    )
                )
            else:
                entries.append(
                    (self.run_display_label(run), self.run_full_label(run), self.result)
                )
        return entries

    def runs_to_compare(self) -> dict[str, PowerFlowResult]:
        """``{legend name: shown result}``: the active run, then the compared runs."""
        return {name: result for name, _, result in self._entries()}

    def abbreviations(self) -> dict[str, str]:
        """``{short name: full label}`` for the compared runs shown as ``Run N``."""
        return {name: full for name, full, _ in self._entries() if name != full}

    def active_label(self) -> str:
        entries = self._entries()
        return entries[0][0] if entries else ""

    def active_full_label(self) -> str:
        entries = self._entries()
        return entries[0][1] if entries else ""

    @property
    def baseline(self) -> str:
        """Name of the run that differences are measured from: the chosen one,
        else the OPF when it is shown next to its exact power flow, else the
        shown run."""
        names = [name for name, _, _ in self._entries()]
        if self.baseline_choice in names:
            return self.baseline_choice
        if self._showing_both_views():
            return names[1]
        return names[0] if names else ""

    def choose_baseline(self, name: str) -> None:
        self.baseline_choice = name

    def show(self, view: str) -> None:
        """Show the OPF variables (``"opf"``) or the exact ``"fbs"``/``"opendss"``
        power flow of the OPF setpoints, solving it on first use."""
        if self.opf_result is None or self.case is None:
            return
        if view != "opf" and view not in self.exact_results:
            exact = self.case.run_pf(solver=view, opf_result=self.opf_result)
            # Power flow does not decide these; they are the OPF's setpoints and
            # dispatch, which the power flow applied.
            for name in ("soc", "reg_taps", "tap_ratios"):
                if getattr(exact, name) is None:
                    setattr(exact, name, getattr(self.opf_result, name))
            self.exact_results[view] = exact
        self.view = view
        self.result = self.opf_result if view == "opf" else self.exact_results[view]
        run = self.get_run(self.active_id)
        if run is not None:
            run.result, run.view = self.result, view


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


def _record_failure(state: DashboardState, error: Exception) -> None:
    """Note that a run raised. An infeasible problem is an expected outcome, so
    it only marks the header chip; anything else also opens the Solver log."""
    if "infeasible" in str(error).lower():
        state.run_failure = "infeasible"
    else:
        state.run_failure = "failed"
        state.open_log_tab = True


def run_info(
    analysis: str, wrapper: str, formulation: str, objective: str
) -> dict[str, str]:
    """Backend, formulation and objective name of an OPF run, for the OPF card."""
    if analysis != "opf":
        return {}
    labels = {o["value"]: o["label"] for o in objective_options(wrapper, formulation)}
    name = labels.get(objective, objective).replace("Minimize ", "min ")
    return {
        "backend": BACKEND_LABELS.get(wrapper, wrapper),
        "formulation": FORMULATION_LABELS.get(formulation, formulation),
        "objective_name": name,
    }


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


def _run_note(result: PowerFlowResult) -> str:
    """Short headline number for a run's chip: the objective value, else the
    losses (e.g. ``obj 0.197`` or ``3.45 % loss``). Empty if there is neither."""
    if result.objective_value is not None:
        return f"obj {result.objective_value:.4g}"
    percent = loss_percent(result)
    return "" if percent is None else f"{percent:.2f} % loss"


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


TIME_STEP_TABS = ("Voltages", "Power Flows", "Generators")


def _selection_inputs(tab: str) -> set[str]:
    """Bus/time/view inputs a tab's content depends on."""
    if tab == SELECTED_BUS_TAB:
        return {"bus-select", "time-step"}
    if tab in TIME_STEP_TABS:
        return {"time-step"}  # these plots are drawn at the slider's step
    if tab == TIMESERIES_TAB:
        return {"phase-view"}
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
    return {t: clock_label(t, delta_t) for t in steps[::stride]}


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
    if result is not None:
        state.add_run()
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
        State("wrapper", "value"),
    )
    def update_wrappers(formulation, current):
        """Backends that can run the formulation; keep the chosen one if it can."""
        wrappers = dashboard_formulations()[formulation]
        return backend_options(wrappers), current if current in wrappers else wrappers[
            0
        ]

    @app.callback(
        Output("solver", "options"),
        Output("solver", "value"),
        Output("solver-note", "children"),
        Output("solver-note", "className"),
        Output("run-button", "disabled"),
        Input("wrapper", "value"),
        Input("formulation", "value"),
        Input("objective", "value"),
        Input("cap-control", "value"),
        Input("reg-control", "value"),
        Input("analysis", "value"),
        State("solver", "value"),
    )
    def update_solvers(
        wrapper, formulation, objective, cap_control, reg_control, analysis, current
    ):
        mi_controls = [*(cap_control or []), *(reg_control or [])]
        problem = problem_class(formulation, objective, mi_controls, wrapper)
        options = solver_options(wrapper, problem)
        usable = [o["value"] for o in options if not o.get("disabled")]
        if not usable:
            note = f"Problem type {problem}: no installed solver supports it."
            # Block the run: this combination has no solver (power flow needs none).
            return options, current, note, "note warning", analysis == "opf"
        if current in usable:
            return options, current, f"Problem type: {problem}", "note", False
        # The chosen solver cannot solve this problem: say so and switch.
        value = usable[0]
        previous = (
            default_solver(wrapper, problem) if current == DEFAULT_SOLVER else current
        )
        names = {o["value"]: o["label"] for o in options}
        note = (
            f"Problem type: {problem}. {solver_label(previous)} cannot solve it; "
            f"using {names[value]}."
        )
        return options, value, note, "note warning", False

    @app.callback(
        Output("objective", "options"),
        Output("objective", "value"),
        Input("wrapper", "value"),
        Input("formulation", "value"),
        State("objective", "value"),
    )
    def update_objectives(wrapper, formulation, current):
        options = objective_options(wrapper, formulation)
        names = [o["value"] for o in options]
        return options, current if current in names else names[0]

    @app.callback(
        Output("result-view-field", "style"),
        Output("result-view", "options"),
        Input("version", "data"),
        Input("exact-method", "value"),
    )
    def show_result_view_toggle(_version, method):
        """The OPF / exact power flow toggle appears once an OPF has run."""
        exact_label = f"Exact PF ({solver_label(method or 'fbs')})"
        options = [
            {"label": "OPF result", "value": "opf"},
            {"label": exact_label, "value": "exact"},
            {"label": "Both", "value": "both"},
        ]
        return ({} if state.opf_result is not None else {"display": "none"}), options

    @app.callback(
        Output("show-exact", "value", allow_duplicate=True),
        Input("result-view", "value"),
        State("show-exact", "value"),
        prevent_initial_call=True,
    )
    def toggle_to_checkbox(view, show_exact):
        """The Showing toggle drives the exact-power-flow checkbox in the sidebar."""
        wanted = ["exact"] if view in ("exact", "both") else []
        return no_update if bool(show_exact) == bool(wanted) else wanted

    @app.callback(
        Output("version", "data", allow_duplicate=True),
        Input("result-view", "value"),
        State("version", "data"),
        prevent_initial_call=True,
    )
    def set_view_comparison(view, version):
        """Both: compare the OPF with its exact power flow in every tab."""
        if state.compare_views == (view == "both"):
            return no_update
        state.compare_views = view == "both"
        return version + 1

    @app.callback(
        Output("result-view", "value"),
        Input("show-exact", "value"),
        State("result-view", "value"),
        prevent_initial_call=True,
    )
    def checkbox_to_toggle(show_exact, view):
        """Keep the Showing toggle in step with the exact-power-flow checkbox."""
        wanted = "exact" if show_exact else "opf"
        if view == wanted or (view == "both" and show_exact):
            return no_update
        return wanted

    @app.callback(
        Output("phase-view-field", "style"),
        Input("result-tabs", "value"),
        Input("version", "data"),
    )
    def show_net_load_toggle(tab, _version):
        """Total or per-phase power applies to a single run's Timeseries tab."""
        single_run = len(state.runs_to_compare()) == 1
        return {} if tab == TIMESERIES_TAB and single_run else {"display": "none"}

    @app.callback(
        Output("objective-field", "title"),
        Input("objective", "value"),
        Input("wrapper", "value"),
        Input("formulation", "value"),
    )
    def show_objective_name(objective, wrapper, formulation):
        """Tooltip with the full objective name (the dropdown can cut it off)."""
        labels = {
            o["value"]: o["label"] for o in objective_options(wrapper, formulation)
        }
        return labels.get(objective, "")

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
        Output("exact-method", "disabled"),
        Input("show-exact", "value"),
    )
    def enable_exact_method(show_exact):
        return not show_exact

    @app.callback(
        [
            Output(f"{key}-{prop}", out)
            for key in ("gen", "bat", "cap", "reg")
            for prop, out in (("label", "children"), ("label", "className"))
        ]
        + [Output(f"{key}-control", "options") for key in ("gen", "bat", "cap", "reg")],
        Input("version", "data"),
    )
    def show_control_rows(_version):
        """Device counts next to each control row; rows without devices grey out."""
        rows = control_rows(state.case)
        outputs: list = []
        for key in ("gen", "bat", "cap", "reg"):
            outputs += [rows[key][0], rows[key][1]]
        return [*outputs, *[rows[key][2] for key in ("gen", "bat", "cap", "reg")]]

    @app.callback(
        Output("version", "data"),
        Output("status", "children"),
        Output("case-dirty", "data", allow_duplicate=True),
        Output("run-name", "value"),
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
        State("cap-control", "value"),
        State("reg-control", "value"),
        State("solver", "value"),
        State("pf-solver", "value"),
        State("show-exact", "value"),
        State("exact-method", "value"),
        State("target", "value"),
        State("run-name", "value"),
        State("replace-run", "value"),
        State("version", "data"),
        State("case-dirty", "data"),
        running=[
            (Output("run-button", "hidden"), True, False),
            (Output("cancel-button", "hidden"), False, True),
        ],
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
        cap_control,
        reg_control,
        solver,
        pf_solver,
        show_exact,
        exact_method,
        target,
        run_name,
        replace_run,
        version,
        case_dirty,
    ):
        if state.busy:
            return no_update, no_update, no_update, no_update
        state.busy = True
        replace_id = state.active_id if replace_run else None
        state.cancel_requested.clear()
        mi_controls = [*(cap_control or []), *(reg_control or [])]
        messages = []
        log = state.solver_log
        state.run_failure = ""
        # This is the UI boundary: report any failure instead of crashing the app.
        # Failures go to the Solver log tab and the header chip, not the sidebar.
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
                log.add(messages[-1])
            if ctx.triggered_id == "run-button":
                log.add(f"Running {analysis.upper()} on {state.case.name} ...")
                job = partial(
                    run_case,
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
                result = run_in_subprocess(job, state.cancel_requested, log)
                state.clear_results()
                state.result = result
                state.view = "opf"
                state.run_label = result.run_label
                state.run_info = run_info(analysis, wrapper, formulation, objective)
                log.add_result(result)
                log.add(_run_message(result))
                if result.converged and analysis == "opf":
                    state.opf_result = result
                dropped = state.add_run(run_name, replace_id)
                if not result.converged:
                    # Infeasible runs are expected; the header chip shows the status.
                    return version + 1, "", case_dirty, ""
                messages.append(_run_message(result))
                if state.opf_result is not None:
                    view = result_view(show_exact, exact_method)
                    if view != "opf":
                        state.show(view)
                        messages.append(f"Exact {_run_message(state.result)}")
                        log.add(messages[-1])
                if dropped:
                    messages.append(
                        f"Dropped {dropped} (at most {MAX_RUNS} runs kept)."
                    )
        except RunCancelled:
            log.add("Run cancelled.")
            return version + 1, "Run cancelled.", case_dirty, no_update
        except Exception as exc:
            logger.exception("Dashboard load/run failed")
            log.add_error("Run failed", exc)
            _record_failure(state, exc)
            return version + 1, "", case_dirty, no_update
        finally:
            state.busy = False
        cleared_name = "" if ctx.triggered_id == "run-button" else no_update
        return version + 1, " ".join(messages), case_dirty, cleared_name

    @app.callback(
        Output("status", "children", allow_duplicate=True),
        Input("cancel-button", "n_clicks"),
        prevent_initial_call=True,
    )
    def cancel_run(_clicks):
        """Stop the run in progress; ``load_or_run`` then reports it cancelled."""
        state.cancel_requested.set()
        return "Cancelling ..."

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
        state.run_failure = ""
        try:
            state.show(view)
        except Exception as exc:
            logger.exception("Exact power flow (%s) failed", view)
            state.solver_log.add_error(f"Exact power flow ({view}) failed", exc)
            _record_failure(state, exc)
            return version + 1, ""
        return version + 1, f"Showing {_VIEW_LABELS[view].lower()}."

    @app.callback(
        Output("version", "data", allow_duplicate=True),
        Input({"type": "run-select", "index": ALL}, "n_clicks"),
        State("version", "data"),
        prevent_initial_call=True,
    )
    def select_run(_clicks, version):
        # Re-rendered chips also fire with n_clicks=None; ignore those.
        if not ctx.triggered or not ctx.triggered[0]["value"]:
            return no_update
        state.activate(ctx.triggered_id["index"])
        return version + 1

    @app.callback(
        Output("version", "data", allow_duplicate=True),
        Input({"type": "run-compare", "index": ALL}, "value"),
        State("version", "data"),
        prevent_initial_call=True,
    )
    def compare_run(values, version):
        """Sync the compared runs with the chips' checkboxes."""
        wanted = {
            item["id"]["index"]: "compare" in (item["value"] or [])
            for item in ctx.inputs_list[0]
        }
        before = list(state.compared_ids)
        for run_id, compared in wanted.items():
            state.set_compared(run_id, compared)
        return no_update if state.compared_ids == before else version + 1

    @app.callback(
        Output("version", "data", allow_duplicate=True),
        Input({"type": "run-close", "index": ALL}, "n_clicks"),
        State("version", "data"),
        prevent_initial_call=True,
    )
    def close_run(_clicks, version):
        if not ctx.triggered or not ctx.triggered[0]["value"]:
            return no_update
        state.close_run(ctx.triggered_id["index"])
        return version + 1

    @app.callback(
        Output("download", "data"),
        Input({"type": "run-download", "index": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def download_results(_clicks):
        if not ctx.triggered or not ctx.triggered[0]["value"]:
            return no_update  # re-rendered buttons also fire with n_clicks=None
        run = state.get_run(ctx.triggered_id["index"])
        if run is None:
            return no_update
        archive = result_archive(run.result)
        name = re.sub(r"[^\w.-]+", "_", run.label).strip("_") or "results"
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
        Output("run-chips", "children"),
        Output("flow-type", "options"),
        Output("units", "options"),
        Output("units", "value"),
        Input("version", "data"),
        State("result-tabs", "value"),
        State("show-exact", "value"),
        State("exact-method", "value"),
        State("units", "value"),
    )
    def refresh_views(_version, current_tab, show_exact, exact_method, units):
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

        tab_names = [SUMMARY_TAB, SELECTED_BUS_TAB, SOLVER_LOG_TAB]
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
        if state.open_log_tab:  # a run just failed: show why
            tab, state.open_log_tab = SOLVER_LOG_TAB, False

        return (
            first,
            last,
            _slider_marks(steps, delta_t),
            first,
            slider_style,
            bus_options,
            tabs,
            tab,
            *header_status(
                state.case, state.result, _shown_view_label(view), state.run_failure
            ),
            run_chips(
                state.runs,
                state.active_id,
                state.compared_ids,
                state.run_full_label,
                lambda run: _run_note(run.result),
            ),
            line_width_options(state.result),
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
        state.choose_baseline(chosen)
        return version + 1

    @app.callback(
        Output("network", "figure"),
        Input("version", "data"),
        Input("time-step", "value"),
        Input("show-phases", "value"),
        Input("flow-type", "value"),
        State("bus-select", "value"),
    )
    def draw_network(_version, t, show_phases, flow_type, bus_id):
        if state.case is None:
            return _message_figure("Load a case to see the network")
        result = state.result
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
        state.ring_index = selection_trace_index(fig)
        if bus_id in state.bus_xy:
            x, y = state.bus_xy[bus_id]
            fig.data[state.ring_index].update(x=[x], y=[y])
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
        patch["data"][state.ring_index]["x"] = [x]
        patch["data"][state.ring_index]["y"] = [y]
        return patch, SELECTED_BUS_TAB if bus_id is not None else no_update

    @app.callback(
        Output("tab-content", "children"),
        Input("result-tabs", "value"),
        Input("bus-select", "value"),
        Input("time-step", "value"),
        Input("version", "data"),
        Input("units", "value"),
        Input("phase-view", "value"),
        State("show-exact", "value"),
        State("exact-method", "value"),
    )
    def render_tab(
        tab, bus_id, t, _version, units, phase_view, show_exact, exact_method
    ):
        # Several inputs can change in one call (e.g. on page load), so skip only
        # when the bus/time selection is all that changed and this tab ignores it.
        comparing = len(state.runs_to_compare()) > 1
        changed = set(ctx.triggered_prop_ids.values())
        if changed and changed <= {"bus-select", "time-step", "phase-view"}:
            if not changed & _selection_inputs(tab):
                return no_update
        if tab == SOLVER_LOG_TAB:
            text = (
                state.solver_log.text() or "No output yet. Run a case to see it here."
            )
            return html.Pre(text, className="terminal")
        if tab == SUMMARY_TAB:
            if state.case is None:
                return html.P("Load a case to get started.", className="hint")
            if comparing:
                return comparison_summary(
                    state.case,
                    state.active_full_label(),
                    state.runs_to_compare(),
                    state.baseline,
                    state.abbreviations(),
                )
            # The tables convert p.u. to kW/kvar themselves; the voltage range stays p.u.
            return summary_content(
                state.case,
                state.result,
                display_units(state.result, units),
                state.run_info,
            )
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
        step = t if len(time_steps(state.result)) > 1 else None
        if tab not in report_tabs(shown):
            return no_update
        # UI boundary: show a plotting failure in the tab instead of a blank 500.
        try:
            if comparing:
                tabs = comparison_tabs(
                    runs, state.baseline, step, primary=state.active_label()
                )
                figures = tabs[tab]() if tab in tabs else []
            elif tab == TIMESERIES_TAB:
                per_phase = phase_view == "phase"
                figures = [shown.plot_system_timeseries(per_phase=per_phase)]
            else:
                figures = report_tabs(shown, step)[tab]()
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


def free_port(host: str, preferred: int, attempts: int = 50) -> int:
    """``preferred`` if nothing listens there, else the next free port, so
    several dashboards can run at once."""
    for port in range(preferred, preferred + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if probe.connect_ex((host, port)) != 0:  # nothing accepted the connection
                return port
    raise RuntimeError(f"No free port found in {preferred}-{preferred + attempts - 1}.")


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
        Address to serve on. If ``port`` is taken, the next free port is used
        (the URL is printed and opened in the browser).
    open_browser : bool
        Open the dashboard in the default browser once the server starts.
    **run_kwargs
        Passed to ``Dash.run`` (e.g. ``debug=True``, ``jupyter_mode="tab"``).
    """
    chosen = free_port(host, port)
    if chosen != port:
        print(f"Port {port} is in use; serving on port {chosen} instead.")
    port = chosen
    app = create_app(case, result)
    if open_browser:
        url = f"http://{host}:{port}/"
        threading.Timer(1.0, webbrowser.open, args=[url]).start()
    # The reloader would restart the process and lose the preloaded case/result.
    app.run(host=host, port=port, use_reloader=False, **run_kwargs)
