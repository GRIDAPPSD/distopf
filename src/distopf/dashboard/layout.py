"""Dash component tree for the dashboard.

Layout only; behaviour lives in ``app.py``. Component ids are the contract
between the two.

Structure::

    header       title + run status chip
    sidebar      Case card, Modify case card, Run card
    main         network card (toolbar, plot, timeline) | results card (tabs)
"""

from __future__ import annotations

from typing import Callable, Optional

from dash import dcc, get_asset_url, html

from distopf import CASES_DIR
from distopf.api import Case, available_solvers, formulation_wrappers
from distopf.dashboard.compare import MAX_RUNS, Run
from distopf.dashboard.units import PER_UNIT, UNIT_OPTIONS
from distopf.solver_support import (
    WRAPPER_OBJECTIVES,
    formulation_objectives,
    solver_name as solver_label,
    solver_supports,
)
from distopf.report import (
    case_one_line,
    case_summary_rows,
    comparison_table,
    key_results,
    run_rows,
    solver_rows,
    status_word,
    totals_table,
)
from distopf.utils.results_comparison import split_by_network
from distopf.results import PowerFlowResult

# Checkbox values for generator and battery control; "P" and "Q" together mean "PQ".
CONTROL_OPTIONS = [
    {"label": "P", "value": "P"},
    {"label": "Q", "value": "Q"},
]
CAPACITOR_CONTROL_OPTIONS = [{"label": "Switching", "value": "capacitors"}]
REGULATOR_CONTROL_OPTIONS = [{"label": "Tap control", "value": "regulators"}]
# Backends the dashboard does not offer (docs steer users to Pyomo and CVXPY).
LEGACY_BACKENDS = ("matrix", "matrix_bess")
# Display names for dropdown values (the raw names stay the option values).
FORMULATION_LABELS = {
    "branchflow": "BranchFlow (exact)",
    "socp": "BranchFlow SOCP",
    "sdp": "BranchFlow SDP",
    "lindist": "LinDistFlow",
}
BACKEND_LABELS = {
    "pyomo": "Pyomo",
    "cvxpy": "CVXPY",
}
PF_SOLVERS = [
    {"label": "FBS (forward-backward sweep)", "value": "fbs"},
    {"label": "OpenDSS", "value": "opendss"},
]
DEFAULT_SOLVER = ""  # let the wrapper pick its own default
SUMMARY_TAB = "Summary"
SELECTED_BUS_TAB = "Selected bus"
SOLVER_LOG_TAB = "Solver log"
TIMESERIES_TAB = "Timeseries"
PHASE_VIEWS = [
    {"label": "Total", "value": "total"},
    {"label": "Per phase", "value": "phase"},
]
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


def dashboard_formulations() -> dict[str, list[str]]:
    """``formulation_wrappers()`` without the legacy matrix backends; formulations
    only the matrix backends can run are dropped."""
    allowed = {
        name: [w for w in wrappers if w not in LEGACY_BACKENDS]
        for name, wrappers in formulation_wrappers().items()
    }
    return {name: wrappers for name, wrappers in allowed.items() if wrappers}


def formulation_options() -> list[dict[str, str]]:
    return [
        {"label": FORMULATION_LABELS.get(name, name), "value": name}
        for name in dashboard_formulations()
    ]


def backend_options(backends: list[str]) -> list[dict[str, str]]:
    return [
        {"label": BACKEND_LABELS.get(name, name), "value": name} for name in backends
    ]


def control_rows(case: Optional[Case]) -> dict[str, tuple[str, str, list[dict]]]:
    """Per control row (``gen``, ``bat``, ``cap``, ``reg``): label text with the
    device count, label class, and checkbox options.

    Rows for device types the case does not have are greyed out and disabled.
    """
    rows = {
        "gen": ("Generators", "gen_data", CONTROL_OPTIONS),
        "bat": ("Batteries", "bat_data", CONTROL_OPTIONS),
        "cap": ("Capacitors", "cap_data", CAPACITOR_CONTROL_OPTIONS),
        "reg": ("Regulators", "reg_data", REGULATOR_CONTROL_OPTIONS),
    }
    result = {}
    for key, (name, attribute, options) in rows.items():
        count = None if case is None else len(getattr(case, attribute))
        missing = count == 0
        text = name if count is None else f"{name} ({count})"
        result[key] = (
            text,
            "control-label disabled" if missing else "control-label",
            [{**option, "disabled": missing} for option in options],
        )
    return result


def _section(title: str) -> html.H3:
    return html.H3(title, className="section-title")


def _control_row(
    key: str,
    component_id: str,
    value: list[str],
    rows: dict[str, tuple[str, str, list[dict]]],
    badge: bool = False,
) -> html.Div:
    """One device row of the controls grid: label with count, checkboxes, MI badge."""
    text, label_class, options = rows[key]
    mixed_integer = html.Span(
        "MI",
        className="badge",
        title="Mixed-integer: turns the problem into a MILP or MIQP",
    )
    return html.Div(
        [
            html.Span(text, id=f"{key}-label", className=label_class),
            dcc.Checklist(
                id=component_id,
                options=options,
                value=value,
                className="checklist control-cells",
            ),
            mixed_integer if badge else html.Span(),
        ],
        className="control-row",
    )


def _controls_grid(initial_case: Optional[Case]) -> html.Div:
    rows = control_rows(initial_case)
    header = html.Div(
        [
            html.Span(),
            html.Div(
                [
                    html.Span("P", title="Active power"),
                    html.Span("Q", title="Reactive power"),
                ],
                className="control-cells control-columns",
            ),
            html.Span(),
        ],
        className="control-row",
    )
    return html.Div(
        [
            header,
            _control_row("gen", "gen-control", ["P", "Q"], rows),
            _control_row("bat", "bat-control", ["P"], rows),
            _control_row("cap", "cap-control", [], rows, badge=True),
            _control_row("reg", "reg-control", [], rows, badge=True),
        ],
        className="control-group",
    )


def _run_card(initial_case: Optional[Case] = None) -> html.Section:
    formulations = dashboard_formulations()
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
                _section("Problem"),
                html.Div(
                    _field(
                        "Objective",
                        _dropdown(
                            "objective",
                            objective_options("pyomo"),
                            "loss_min",
                            clearable=False,
                        ),
                    ),
                    id="objective-field",
                    title=WRAPPER_OBJECTIVES["pyomo"]["loss_min"][0],
                ),
                html.Div(
                    [
                        _field(
                            "Backend",
                            _dropdown(
                                "wrapper",
                                backend_options(formulations["lindist"]),
                                formulations["lindist"][0],
                                clearable=False,
                            ),
                        ),
                        _field(
                            "Formulation",
                            _dropdown(
                                "formulation",
                                formulation_options(),
                                "lindist",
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
                _section("Controls"),
                _controls_grid(initial_case),
                _section("Exact power flow"),
                dcc.Checklist(
                    id="show-exact",
                    options=[
                        {
                            "label": "Run exact power flow at OPF setpoints",
                            "value": "exact",
                        }
                    ],
                    value=[],
                    className="checklist",
                ),
                # Enabled while "Run exact power flow at OPF setpoints" is checked.
                html.Div(
                    [
                        _field(
                            "Method",
                            _dropdown(
                                "exact-method",
                                PF_SOLVERS,
                                "fbs",
                                clearable=False,
                                disabled=True,
                            ),
                        ),
                        html.P(
                            "The OPF gives setpoints and approximate states; "
                            "power flow at those setpoints gives the exact result.",
                            className="hint-text",
                        ),
                    ],
                    id="exact-method-field",
                    className="stack indent",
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


def objective_options(
    wrapper: str, formulation: Optional[str] = "lindist"
) -> list[dict[str, str]]:
    """Objective dropdown options the wrapper accepts for the formulation."""
    return [
        {"label": label, "value": name}
        for name, (label, _) in formulation_objectives(wrapper, formulation).items()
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
    options = [option(DEFAULT_SOLVER, default, f"Default ({solver_label(default)})")]
    options += [
        option(name, name, solver_label(name)) for name in available_solvers(wrapper)
    ]
    return options


def run_chips(
    runs: list[Run],
    active_id: Optional[int],
    compared_ids: list[int],
    display_label: Callable[[Run], str],
    metric: Callable[[Run], str] = lambda run: "",
) -> list:
    """The strip of kept runs above the results.

    Click a run to show it; tick Compare on the others to show them together
    with it. Each run can be downloaded or closed.
    """
    if not runs:
        return []
    chips = []
    for run in runs:
        index = run.run_id
        label = display_label(run)
        shown = index == active_id
        parts = [
            html.Button(
                [
                    html.Span(str(index + 1), className="run-number"),
                    html.Span(label, className="run-text"),
                    html.Span(metric(run), className="run-metric"),
                ],
                id={"type": "run-select", "index": index},
                className="run-select",
                title=label,
            )
        ]
        if not shown:
            parts.append(
                dcc.Checklist(
                    id={"type": "run-compare", "index": index},
                    options=[{"label": "Compare", "value": "compare"}],
                    value=["compare"] if index in compared_ids else [],
                    className="run-compare",
                )
            )
        parts += [
            html.Button(
                "⤓",
                id={"type": "run-download", "index": index},
                className="unpin",
                title="Download this run as a zip",
            ),
            html.Button(
                "×",
                id={"type": "run-close", "index": index},
                className="unpin",
                title="Forget this run",
            ),
        ]
        classes = ["run-chip"]
        classes += ["shown"] if shown else []
        classes += ["compared"] if index in compared_ids else []
        chips.append(html.Div(parts, className=" ".join(classes)))
    return [
        html.Span(
            f"Runs (up to {MAX_RUNS})",
            className="field-label",
            title="Each run is kept automatically. Click one to show it, or tick "
            "Compare to show it together with the shown run.",
        ),
        *chips,
    ]


def _run_footer() -> html.Div:
    """Run button and status, pinned to the bottom of the sidebar."""
    return html.Div(
        [
            dcc.Input(
                id="run-name",
                type="text",
                placeholder="Run name (optional)",
                className="input",
                maxLength=40,
            ),
            html.Div(
                dcc.Checklist(
                    id="replace-run",
                    options=[{"label": "Replace shown run", "value": "replace"}],
                    value=[],
                    className="checklist",
                ),
                title="Put the new result in place of the shown run instead of "
                "adding another",
            ),
            html.Button("Run", id="run-button", className="button primary"),
            # Takes the Run button's place while a run is in progress.
            html.Button(
                "Cancel", id="cancel-button", className="button danger", hidden=True
            ),
            dcc.Loading(html.Div(id="status", className="status"), type="dot"),
        ],
        className="sidebar-footer",
    )


def sidebar(initial_case: Optional[Case]) -> html.Aside:
    return html.Aside(
        [
            _case_card(initial_case),
            _modify_card(initial_case),
            _run_card(initial_case),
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
                [
                    # Shown once an OPF has run: its variables or the exact power flow.
                    html.Div(
                        [
                            html.Span("Showing", className="field-label"),
                            _segmented(
                                "result-view",
                                [
                                    {"label": "OPF result", "value": "opf"},
                                    {"label": "Exact PF", "value": "exact"},
                                ],
                                "opf",
                            ),
                        ],
                        id="result-view-field",
                        className="toggle-group",
                        style={"display": "none"},
                        title="Switch between the OPF variables and the exact power "
                        "flow of the OPF setpoints",
                    ),
                    # Shown on the Timeseries tab while a single run is shown.
                    html.Div(
                        [
                            html.Span("Power", className="field-label"),
                            _segmented("phase-view", PHASE_VIEWS, "total"),
                        ],
                        id="phase-view-field",
                        className="toggle-group",
                        style={"display": "none"},
                        title="Show active and reactive power in total or per phase",
                    ),
                    _segmented("units", UNIT_OPTIONS, PER_UNIT),
                ],
                className="units-toggle",
                title="Show voltages and powers per-unit or in kV, kW and kvar",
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
            dcc.Download(id="download"),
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
                    html.Main(
                        [
                            html.Div(id="run-chips", className="run-chips"),
                            html.Div(
                                [_network_card(), _results_card()],
                                className="main-cards",
                            ),
                        ],
                        className="main",
                    ),
                ],
                className="app-body",
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Summary tab content
# ---------------------------------------------------------------------------


def _table(
    caption: str,
    header: list[str],
    rows: list[list[str]],
    class_name: str = "",
    muted: tuple[int, ...] = (),
) -> html.Table:
    """Table with a caption; rows whose index is in ``muted`` are greyed out."""
    head = [html.Tr([html.Th(h) for h in header])] if header else []
    body = [
        html.Tr(
            [html.Th(row[0]), *[html.Td(cell) for cell in row[1:]]],
            className="muted" if i in muted else "",
        )
        for i, row in enumerate(rows)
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


def _rows(pairs: list[tuple[str, str]]) -> list[list[str]]:
    return [list(pair) for pair in pairs]


def _metric_cards(result: PowerFlowResult) -> html.Div:
    """Row of compact headline cards; unavailable values are left out."""
    return html.Div(
        [
            html.Div(
                [
                    html.Span(label, className="metric-label"),
                    html.Span(value, className="metric-value"),
                ],
                className="metric",
            )
            for label, value in key_results(result)
        ],
        className="metrics",
    )


def _solver_tables(
    result: Optional[PowerFlowResult], run_info: dict[str, str]
) -> list[html.Table]:
    """The OPF card, plus an Exact power flow card when the shown result is an
    exact power flow run at an OPF's setpoints. ``run_info`` names the OPF's
    backend, formulation and objective."""
    if result is None:
        return [_table("Solver", [], [["Status", "Not run"]])]
    from_opf = result.opf_result is not None
    first = result.opf_result if from_opf else result
    title = "OPF" if first.result_type == "opf" else "Power flow"
    tables = [_table(title, [], _rows(solver_rows(first, **run_info)))]
    if from_opf:
        title = f"Exact power flow ({solver_label(result.solver)})"
        tables.append(_table(title, [], _rows(solver_rows(result))))
    return tables


def summary_content(
    case: Optional[Case],
    result: Optional[PowerFlowResult],
    units: str = PER_UNIT,
    run_info: Optional[dict[str, str]] = None,
) -> html.Div:
    """The Summary tab: headline cards, Results (left) and Solver (right) columns,
    and the collapsed case summary.

    ``result`` is in p.u.; ``units`` decides whether totals show kW/kvar or p.u.
    ``run_info`` has the OPF's ``backend``, ``formulation`` and ``objective_name``.
    """
    if case is None:
        return html.Div(html.P("Load a case to get started.", className="hint"))
    per_unit = units == PER_UNIT
    results: list = [html.H3("Results", className="section-title")]
    if result is None:
        results.append(_table("Run metrics", [], [["Status", "Not run"]]))
    else:
        totals = totals_table(result, per_unit=per_unit)
        if totals is not None:
            results.append(
                _table(
                    totals.caption,
                    totals.header,
                    totals.rows,
                    "totals",
                    muted=totals.muted,
                )
            )
        results.append(_table("Run metrics", [], _rows(run_rows(result, per_unit))))
    solver = [
        html.H3("Solver", className="section-title"),
        *_solver_tables(result, run_info or {}),
    ]
    case_details = html.Details(
        [
            html.Summary(case_one_line(case), className="case-line"),
            _table("Case summary", [], _rows(case_summary_rows(case, per_unit))),
        ],
        className="case-details",
    )
    return html.Div(
        [
            *([_metric_cards(result)] if result is not None else []),
            html.Div(
                [
                    html.Div(results, className="summary-col"),
                    html.Div(solver, className="summary-col"),
                ],
                className="summary-columns",
            ),
            case_details,
        ]
    )


def comparison_summary(
    case: Case,
    current_label: str,
    runs: dict[str, PowerFlowResult],
    baseline: str,
    abbreviations: Optional[dict[str, str]] = None,
) -> list:
    """Summary tab while runs are compared: baseline picker, then the table.

    ``abbreviations`` maps a short run name (``Run 2``) to its full label."""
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
        *[
            html.P(f"{short}: {full}", className="note")
            for short, full in (abbreviations or {}).items()
        ],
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
    run_failure: str = "",
) -> tuple[str, str]:
    """``(text, css class)`` for the header chip.

    ``view_label`` names an exact power flow view of an OPF result, if shown.
    ``run_failure`` ("infeasible" or "failed") means the last load/run raised;
    details are in the Solver log.
    """
    if case is None:
        return "No case loaded", "chip bad" if run_failure else "chip"
    name = case.name or "case"
    if run_failure:
        return f"{name} · run {run_failure}, see {SOLVER_LOG_TAB}", "chip bad"
    if result is None:
        return (
            f"{name} · steps {step_range(case.start_step, case.n_steps)} · not run",
            "chip",
        )
    kind = f"{result.result_type.upper()} {status_word(result)}"
    parts = [name, view_label or kind]
    if result.objective_value is not None:
        parts.append(f"objective {result.objective_value:.4g}")
    if result.solve_time is not None:
        parts.append(f"{result.solve_time:.2f} s")
    return " · ".join(parts), "chip ok" if result.converged else "chip bad"
