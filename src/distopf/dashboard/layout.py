"""Dash component tree for the dashboard.

Layout only; behaviour lives in ``app.py``. Component ids are the contract
between the two.

Structure::

    header       title + run status chip
    sidebar      Case card, Modify case card, Run card
    main         network card (toolbar, plot, timeline) | results card (tabs)
"""

from __future__ import annotations

from typing import Optional

from dash import dcc, get_asset_url, html

from distopf import CASES_DIR
from distopf.api import Case, available_solvers, formulation_wrappers
from distopf.dashboard.compare import MAX_PINNED, PinnedRun
from distopf.dashboard.units import PER_UNIT, UNIT_OPTIONS
from distopf.solver_support import WRAPPER_OBJECTIVES, solver_supports
from distopf.report import comparison_table, summary_rows, totals_table
from distopf.utils.results_comparison import split_by_network
from distopf.results import PowerFlowResult

# Checkbox values for generator and battery control; "P" and "Q" together mean "PQ".
CONTROL_OPTIONS = [
    {"label": "Active power (P)", "value": "P"},
    {"label": "Reactive power (Q)", "value": "Q"},
]
MI_CONTROL_OPTIONS = [
    {"label": "Switch capacitors", "value": "capacitors"},
    {"label": "Control regulators", "value": "regulators"},
]
PF_SOLVERS = [
    {"label": "FBS (forward-backward sweep)", "value": "fbs"},
    {"label": "OpenDSS", "value": "opendss"},
]
DEFAULT_SOLVER = ""  # let the wrapper pick its own default
SUMMARY_TAB = "Summary"
SELECTED_BUS_TAB = "Selected bus"
# Form fields (id, property) that define the loaded case; editing any marks
# it stale. The browsed path lives in a Store, the rest are input values.
CASE_INPUTS = [
    ("case-builtin", "value"),
    ("case-path", "data"),
    ("start-step", "value"),
    ("n-steps", "value"),
    ("delta-t", "value"),
    ("load-mult", "value"),
    ("gen-mult", "value"),
    ("v-min", "value"),
    ("v-max", "value"),
    ("v-swing", "value"),
    ("cvr-p", "value"),
    ("cvr-q", "value"),
    ("case-enable", "value"),
    ("start-soc", "value"),
]
# Override fields that replace a per-bus case value: input id -> Case.modify arg.
OVERRIDE_FIELDS = {
    "v-min": "v_min",
    "v-max": "v_max",
    "v-swing": "v_swing",
    "cvr-p": "cvr_p",
    "cvr-q": "cvr_q",
}
# "Enable" checklist values -> create_case ignore_* flags (unchecked = ignored).
ENABLE_OPTIONS = {
    "schedule": "Schedules",
    "gen": "Generators",
    "bat": "Batteries",
    "cap": "Capacitors",
    "reg": "Regulators",
}


def disabled_options(enabled: Optional[list[str]]) -> list[str]:
    """The ``ENABLE_OPTIONS`` keys that are unchecked, e.g. ``["bat"]``."""
    return [name for name in ENABLE_OPTIONS if name not in (enabled or [])]


def control_code(selected: Optional[list[str]]) -> str:
    """Checked P/Q boxes as a control variable: ``""``, ``"P"``, ``"Q"`` or ``"PQ"``."""
    return "".join(letter for letter in "PQ" if letter in (selected or []))


def result_view(show_exact: Optional[list[str]], method: Optional[str]) -> str:
    """``"opf"`` or, when "Show exact power flow results" is checked, its method."""
    return method if show_exact and method else "opf"


def builtin_case_names() -> list[str]:
    """Names of the CSV cases shipped in ``distopf.CASES_DIR / "csv"``."""
    return sorted(p.name for p in (CASES_DIR / "csv").iterdir() if p.is_dir())


# ---------------------------------------------------------------------------
# Small building blocks
# ---------------------------------------------------------------------------


def _field(label: str, component, note_id: Optional[str] = None) -> html.Label:
    """Label above an input, with an optional note line underneath."""
    children = [html.Span(label, className="field-label"), component]
    if note_id is not None:
        children.append(html.Small(id=note_id, className="note"))
    return html.Label(children, className="field")


def _number(
    component_id: str, value=None, step="any", placeholder="", debounce=False
) -> dcc.Input:
    return dcc.Input(
        id=component_id,
        type="number",
        value=value,
        step=step,
        placeholder=placeholder,
        debounce=debounce,
        className="input",
    )


def _dropdown(component_id: str, options, value, **kwargs) -> dcc.Dropdown:
    return dcc.Dropdown(
        id=component_id, options=options, value=value, className="dropdown", **kwargs
    )


def _card(title: str, *children, class_name: str = "") -> html.Section:
    return html.Section(
        [html.H2(title, className="card-title"), *children],
        className=f"card {class_name}".strip(),
    )


def _segmented(component_id: str, options, value) -> dcc.RadioItems:
    """Radio buttons styled as a compact segmented control."""
    return dcc.RadioItems(
        id=component_id,
        options=options,
        value=value,
        inline=True,
        className="segmented",
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def _case_card(initial_case: Optional[Case]) -> html.Section:
    # Start the form in sync with a preloaded case so Run matches what it shows.
    initial_builtin, start_step, n_steps, delta_t = None, 0, 1, 1
    if initial_case is not None:
        start_step, n_steps = initial_case.start_step, initial_case.n_steps
        delta_t = initial_case.delta_t
        if initial_case.name in builtin_case_names():
            initial_builtin = initial_case.name
    return _card(
        "Case",
        _field(
            "Built-in case",
            _dropdown(
                "case-builtin",
                builtin_case_names(),
                initial_builtin,
                placeholder="Choose a case",
            ),
        ),
        _field(
            "Or open from disk",
            html.Div(
                [
                    html.Button(
                        "Folder…",
                        id="browse-folder",
                        className="button",
                        title="A CSV case folder",
                    ),
                    html.Button(
                        "File…",
                        id="browse-file",
                        className="button",
                        title="An OpenDSS master (.dss) or CIM (.xml) file",
                    ),
                ],
                className="grid-2",
            ),
        ),
        dcc.Store(id="case-path", data=None),
        html.Div(
            [
                html.Span("No file chosen", id="case-path-display", className="path"),
                html.Button(
                    "×",
                    id="clear-path",
                    className="unpin",
                    title="Clear the chosen path",
                    style={"display": "none"},
                ),
            ],
            className="path-row",
        ),
        html.Div(
            [
                _field("Start step", _number("start-step", start_step, step=1)),
                _field(
                    "End step",
                    _number(
                        "end-step", start_step + n_steps - 1, step=1, debounce=True
                    ),
                ),
                _field("Steps", _number("n-steps", n_steps, step=1)),
                _field("Time resolution (h)", _number("delta-t", delta_t)),
            ],
            className="grid-2",
        ),
        html.Div(
            schedule_info(initial_case), id="schedule-info", className="schedule-info"
        ),
        html.Button("Load case", id="load-button", className="button"),
    )


def _modify_card(initial_case: Optional[Case]) -> html.Details:
    ignored = {
        "schedule": initial_case is not None and initial_case.ignore_schedule,
        "gen": initial_case is not None and initial_case.ignore_gen,
        "bat": initial_case is not None and initial_case.ignore_bat,
        "cap": initial_case is not None and initial_case.ignore_cap,
        "reg": initial_case is not None and initial_case.ignore_reg,
    }
    enabled = [name for name in ENABLE_OPTIONS if not ignored[name]]
    overrides = [
        ("V min", "v-min"),
        ("V max", "v-max"),
        ("V swing", "v-swing"),
        ("CVR P", "cvr-p"),
        ("CVR Q", "cvr-q"),
    ]
    return html.Details(
        open=True,
        className="card",
        children=[
            html.Summary("Modify case", className="card-title"),
            html.P(
                "Blank fields keep the case values. Changes apply on the next "
                "load or run.",
                className="hint-text",
            ),
            html.Div(
                [
                    _field("Load mult", _number("load-mult", placeholder="1.0")),
                    _field("Gen mult", _number("gen-mult", placeholder="1.0")),
                    *[
                        _field(
                            label,
                            _number(component_id, placeholder="case"),
                            note_id=f"{component_id}-note",
                        )
                        for label, component_id in overrides
                    ],
                ],
                className="grid-2",
            ),
            _field(
                "Enable",
                dcc.Checklist(
                    id="case-enable",
                    options=[
                        {"label": label, "value": value}
                        for value, label in ENABLE_OPTIONS.items()
                    ],
                    value=enabled,
                    className="checklist",
                ),
            ),
            # Shown only while batteries are enabled.
            html.Div(
                _field(
                    "Starting SOC (%)",
                    _number("start-soc", placeholder="case", step=1),
                    note_id="start-soc-note",
                ),
                id="start-soc-field",
                style={} if "bat" in enabled else {"display": "none"},
            ),
        ],
    )


def _control_row(label: str, component_id: str, options, value) -> html.Div:
    """A named row of control checkboxes."""
    return html.Div(
        [
            html.Span(label, className="control-label"),
            dcc.Checklist(
                id=component_id, options=options, value=value, className="checklist"
            ),
        ],
        className="control-row",
    )


def _run_card() -> html.Section:
    formulations = formulation_wrappers()
    return _card(
        "Run",
        _field(
            "Analysis",
            _segmented(
                "analysis",
                [
                    {"label": "OPF", "value": "opf"},
                    {"label": "Power flow", "value": "pf"},
                ],
                "opf",
            ),
        ),
        # Shown when Analysis is OPF.
        html.Div(
            id="opf-options",
            className="stack",
            children=[
                html.Div(
                    [
                        _field(
                            "Objective",
                            _dropdown(
                                "objective",
                                objective_options("pyomo"),
                                "loss_min",
                                clearable=False,
                            ),
                        ),
                        _field(
                            "Formulation",
                            _dropdown(
                                "formulation",
                                list(formulations),
                                "lindist",
                                clearable=False,
                            ),
                        ),
                        _field(
                            "Wrapper",
                            _dropdown(
                                "wrapper",
                                formulations["lindist"],
                                formulations["lindist"][0],
                                clearable=False,
                            ),
                        ),
                    ],
                    className="grid-2",
                ),
                html.Div(
                    _field(
                        "Target (p.u.)",
                        dcc.Input(
                            id="target",
                            type="text",
                            placeholder="e.g. 1.2  or  0.4, 0.4, 0.4",
                            className="input",
                        ),
                        note_id="target-note",
                    ),
                    id="target-field",
                    style={"display": "none"},
                ),
                _field(
                    "Solver",
                    _dropdown("solver", [], DEFAULT_SOLVER, clearable=False),
                    note_id="solver-note",
                ),
                _field(
                    "Control",
                    html.Div(
                        [
                            _control_row(
                                "Generators", "gen-control", CONTROL_OPTIONS, ["P", "Q"]
                            ),
                            _control_row(
                                "Batteries", "bat-control", CONTROL_OPTIONS, ["P"]
                            ),
                            _control_row(
                                "Mixed-integer", "mi-controls", MI_CONTROL_OPTIONS, []
                            ),
                        ],
                        className="control-group",
                    ),
                ),
                dcc.Checklist(
                    id="show-exact",
                    options=[
                        {"label": "Show exact power flow results", "value": "exact"}
                    ],
                    value=[],
                    className="checklist",
                ),
                # Shown while "Show exact power flow results" is checked.
                html.Div(
                    [
                        _field(
                            "Method",
                            _dropdown(
                                "exact-method", PF_SOLVERS, "fbs", clearable=False
                            ),
                        ),
                        html.P(
                            "Reruns power flow with the OPF setpoints; change the "
                            "method any time after a run.",
                            className="hint-text",
                        ),
                    ],
                    id="exact-method-field",
                    className="stack",
                    style={"display": "none"},
                ),
            ],
        ),
        # Shown when Analysis is Power flow.
        html.Div(
            id="pf-options",
            className="stack",
            style={"display": "none"},
            children=[
                _field(
                    "Power flow solver",
                    _dropdown("pf-solver", PF_SOLVERS, "fbs", clearable=False),
                ),
            ],
        ),
    )


def line_width_options(result: Optional[PowerFlowResult]) -> list[dict]:
    """Network line-width choices; current-based ones need result currents."""
    has_currents = result is not None and result.currents is not None
    options: list[dict] = [{"label": "P", "value": "p"}, {"label": "Q", "value": "q"}]
    for label, value in (("I", "i"), ("I²R", "i2r"), ("I²X", "i2x")):
        option = {"label": label, "value": value, "disabled": not has_currents}
        options.append(option)
    return options


def objective_options(wrapper: str) -> list[dict[str, str]]:
    """Objective dropdown options the wrapper accepts."""
    return [
        {"label": label, "value": name}
        for name, (label, _) in WRAPPER_OBJECTIVES[wrapper].items()
    ]


def default_solver(wrapper: str, problem: str) -> str:
    """The solver ``run_opf`` uses when none is given ("auto" = CVXPY picks)."""
    if wrapper == "pyomo":
        return "ipopt"
    if wrapper == "matrix":
        # The matrix MI path lets CVXPY choose; the continuous path uses Clarabel.
        return "auto" if problem.startswith("MI") else "clarabel"
    if wrapper == "matrix_bess":
        return "clarabel"
    return "auto"


def solver_options(wrapper: str, problem: str) -> list[dict]:
    """Solver dropdown options for ``wrapper``, greyed out when they can't solve
    ``problem`` (see ``distopf.solver_support``)."""

    def option(value: str, name: str, label: str) -> dict:
        supported = name == "auto" or solver_supports(wrapper, name, problem)
        if supported is False:
            return {
                "label": f"{label} (no {problem})",
                "value": value,
                "disabled": True,
            }
        if supported is None:
            return {"label": f"{label} (unverified)", "value": value}
        return {"label": label, "value": value}

    default = default_solver(wrapper, problem)
    options = [option(DEFAULT_SOLVER, default, f"Default ({default})")]
    options += [option(name, name, name) for name in available_solvers(wrapper)]
    return options


def _compare_card() -> html.Section:
    return _card(
        "Compare",
        html.P(
            f"Pin up to {MAX_PINNED} results, then change settings and run again. "
            "While runs are pinned, every tab compares them with the current one.",
            className="hint-text",
        ),
        dcc.Input(
            id="pin-label",
            type="text",
            placeholder="Label (optional)",
            className="input",
        ),
        html.Div(
            [
                html.Button(
                    "Pin current result",
                    id="pin-button",
                    className="button",
                    disabled=True,
                ),
                html.Button(
                    "Download current",
                    id="download-current",
                    className="button",
                    disabled=True,
                    title="Save the shown result (tables, metrics, input case) as a zip",
                ),
            ],
            className="grid-2",
        ),
        html.Div(id="pinned-list", className="pinned-list"),
        dcc.Download(id="download"),
    )


def pinned_list(pinned: list[PinnedRun]) -> list:
    """One row per pinned run with a remove button."""
    if not pinned:
        return [html.Span("Nothing pinned yet.", className="note")]
    return [
        html.Div(
            [
                html.Span(pin.label, title=pin.label, className="pin-label"),
                html.Button(
                    "⤓",
                    id={"type": "download-pin", "index": pin.pin_id},
                    className="unpin",
                    title="Download this result as a zip",
                ),
                html.Button(
                    "×",
                    id={"type": "unpin", "index": pin.pin_id},
                    className="unpin",
                    title="Remove from comparison",
                ),
            ],
            className="pin",
        )
        for pin in pinned
    ]


def _run_footer() -> html.Div:
    """Run button and status, pinned to the bottom of the sidebar."""
    return html.Div(
        [
            html.Button("Run", id="run-button", className="button primary"),
            dcc.Loading(html.Div(id="status", className="status"), type="dot"),
        ],
        className="sidebar-footer",
    )


def sidebar(initial_case: Optional[Case]) -> html.Aside:
    return html.Aside(
        [
            _case_card(initial_case),
            _modify_card(initial_case),
            _run_card(),
            _compare_card(),
            _run_footer(),
        ],
        className="sidebar",
    )


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------


def _network_card() -> html.Section:
    toolbar = html.Div(
        [
            _field("Phases", _segmented("show-phases", ["abc", "a", "b", "c"], "abc")),
            _field(
                "Line width",
                _segmented("flow-type", line_width_options(None), "p"),
            ),
            _field(
                "Bus",
                _dropdown("bus-select", [], None, placeholder="Click or search a bus"),
            ),
            html.Div(
                _field(
                    "Run shown",
                    _dropdown("network-run", [], None, clearable=False),
                ),
                id="network-run-field",
                className="network-run",
                style={"display": "none"},
            ),
        ],
        className="toolbar",
    )
    timeline = html.Div(
        _field("Time", dcc.Slider(id="time-step", min=0, max=0, step=1)),
        id="time-step-container",
        className="timeline",
    )
    graph = dcc.Graph(
        id="network",
        className="network",
        responsive=True,
        config={"displaylogo": False, "scrollZoom": True},
    )
    return html.Section(
        [html.H2("Network", className="card-title"), toolbar, graph, timeline],
        className="card network-card",
    )


def _results_card() -> html.Section:
    return html.Section(
        [
            html.Div(
                _segmented("units", UNIT_OPTIONS, PER_UNIT),
                className="units-toggle",
                title="Show voltages and powers per-unit or in kV, kW and kVAr",
            ),
            dcc.Tabs(
                id="result-tabs",
                value=SUMMARY_TAB,
                className="tab-bar",
                parent_className="tab-parent",
            ),
            html.Div(id="tab-content", className="tab-body"),
        ],
        className="card results-card",
    )


def build_layout(initial_case: Optional[Case], initial_version: int) -> html.Div:
    return html.Div(
        className="app",
        children=[
            dcc.Store(id="version", data=initial_version),
            dcc.Store(id="case-dirty", data=False),
            html.Header(
                [
                    html.Div(
                        [
                            html.Img(
                                src=get_asset_url("logo.svg"),
                                alt="DistOPF",
                                className="logo",
                            ),
                            html.Span("Dashboard", className="header-sub"),
                        ],
                        className="brand",
                    ),
                    html.Div(id="header-status", className="chip"),
                ],
                className="app-header",
            ),
            html.Div(
                [
                    sidebar(initial_case),
                    html.Main([_network_card(), _results_card()], className="main"),
                ],
                className="app-body",
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Summary tab content
# ---------------------------------------------------------------------------


def _table(
    caption: str, header: list[str], rows: list[list[str]], class_name: str = ""
) -> html.Table:
    head = [html.Tr([html.Th(h) for h in header])] if header else []
    body = [
        html.Tr([html.Th(row[0]), *[html.Td(cell) for cell in row[1:]]]) for row in rows
    ]
    return html.Table(
        className=f"summary {class_name}".strip(),
        children=[html.Caption(caption), *head, *body],
    )


def step_range(first_step: int, n_steps: int) -> str:
    """Time steps covered by a case, e.g. ``12 to 15``."""
    last_step = first_step + n_steps - 1
    return str(first_step) if n_steps == 1 else f"{first_step} to {last_step}"


def schedule_info(case: Optional[Case]) -> list:
    """Hours of schedule data in the case and a min/mean/max line per profile."""
    if case is None:
        return [html.Span("Load a case to see its schedule.", className="note")]
    if case.ignore_schedule:
        return [html.Span("Schedules disabled.", className="note")]
    profiles = [c for c in case.schedules.columns if c != "time"]
    if len(case.schedules) == 0 or not profiles:
        return [html.Span("No schedule data.", className="note")]
    hours = len(case.schedules) * case.delta_t
    first, last = int(case.schedules.index.min()), int(case.schedules.index.max())
    lines = [
        html.Span(
            f"Schedule: {hours:g} h of data, steps {first} to {last}, "
            f"{len(profiles)} profiles",
            className="note",
        )
    ]
    if case.start_step + case.n_steps - 1 > last:
        lines.append(
            html.Span("⚠ Case window runs past the schedule.", className="note warning")
        )
    rows = [
        html.Tr(
            [
                html.Th(name),
                *[
                    html.Td(f"{value:.3g}")
                    for value in (
                        case.schedules[name].min(),
                        case.schedules[name].mean(),
                        case.schedules[name].max(),
                    )
                ],
            ]
        )
        for name in profiles
    ]
    header = html.Tr([html.Th(h) for h in ("Profile", "Min", "Mean", "Max")])
    lines.append(html.Table([header, *rows], className="summary schedule-table"))
    return lines


def summary_tables(
    case: Optional[Case],
    result: Optional[PowerFlowResult],
    units: str = PER_UNIT,
) -> list[html.Table]:
    """The report header tables, or basic case facts before a run.

    ``result`` should already be in the display ``units`` (see
    ``distopf.dashboard.units``); ``units`` picks the labels and totals.
    """
    if case is None:
        return []
    if result is None:
        rows = [
            ["Case", case.name or "n/a"],
            ["Buses", str(len(case.bus_data))],
            ["Branches", str(len(case.branch_data))],
            ["Step range", step_range(case.start_step, case.n_steps)],
            ["Status", "Not run"],
        ]
        return [_table("Case", [], rows)]
    voltage_unit = "p.u." if units == PER_UNIT else "kV"
    rows = [list(row) for row in summary_rows(result, voltage_unit)]
    tables = [_table("Run", [], rows)]
    totals = totals_table(result, per_unit=units == PER_UNIT)
    if totals is not None:
        tables.append(_table(totals.caption, totals.header, totals.rows, "totals"))
    return tables


def comparison_summary(
    case: Case,
    current_label: str,
    runs: dict[str, PowerFlowResult],
    baseline: str,
) -> list:
    """Summary tab while runs are pinned: baseline picker, then the table."""
    header, rows = comparison_table(runs, baseline)
    _, skipped = split_by_network(runs, next(iter(runs)))
    content: list = [
        html.P(f"Current: {current_label}", className="banner"),
        html.Div(
            _field(
                "Baseline for differences",
                dcc.Dropdown(
                    # Pattern id: this dropdown only exists while comparing.
                    id={"type": "baseline-select", "index": 0},
                    options=list(runs),
                    value=baseline,
                    clearable=False,
                    className="dropdown",
                ),
            ),
            className="baseline-picker",
        ),
        html.Div(
            _table("Runs compared", header, rows, "totals compare"),
            className="scroll-x",
        ),
        html.P(
            "Totals are means over time steps. Differences are each run minus "
            "the baseline; |ΔV| covers every bus, phase and time step.",
            className="note",
        ),
    ]
    if skipped:
        content.append(
            html.P(
                "On a different network, so left out of voltage differences and "
                "profile overlays: " + ", ".join(skipped),
                className="note warning",
            )
        )
    return content


def header_status(
    case: Optional[Case],
    result: Optional[PowerFlowResult],
    view_label: Optional[str] = None,
) -> tuple[str, str]:
    """``(text, css class)`` for the header chip.

    ``view_label`` names an exact power flow view of an OPF result, if shown.
    """
    if case is None:
        return "No case loaded", "chip"
    name = case.name or "case"
    if result is None:
        return (
            f"{name} · steps {step_range(case.start_step, case.n_steps)} · not run",
            "chip",
        )
    kind = result.result_type.upper()
    if result.result_type == "opf":
        kind += f" {result.termination_condition or result.solver_status}"
    parts = [name, view_label or kind]
    if result.objective_value is not None:
        parts.append(f"objective {result.objective_value:.4g}")
    if result.solve_time is not None:
        parts.append(f"{result.solve_time:.2f} s")
    return " · ".join(parts), "chip ok" if result.converged else "chip bad"
