"""Dash component tree for the EENS dashboard.

Layout only; behaviour lives in ``app.py``. Component ids are the contract
between the two.

Structure::

    header    title + one-line explanation of EENS
    sidebar   Case, Batteries, Failure rates, Repair cards + status line
    main      KPI tiles, network card (color-by + graph), time-series card
"""

from __future__ import annotations

from dash import dcc, html
from dash.dash_table.DataTable import DataTable

from distopf.metrics.dashboard.figures import COLOR_BY_OPTIONS
from distopf.metrics.dashboard.state import REPAIR_DISTRIBUTIONS, Scenario

ISLAND_MODEL_OPTIONS = [
    {"label": "Shed", "value": "shed"},
    {"label": "Collapse", "value": "collapse"},
]
# (component id, tile label) for the KPI tiles above the network.
KPI_TILES = [
    ("kpi-conditional", "EENS per fault (kWh)"),
    ("kpi-annualized", "Annualized EENS (kWh/yr)"),
    ("kpi-step-risk", "Step risk (kWh)"),
]
BATTERY_COLUMNS = [
    {"id": "device", "name": "Device", "editable": False},
    {"id": "bus", "name": "Bus", "editable": False},
    {"id": "usable_kwh", "name": "Usable kWh", "type": "numeric", "editable": False},
    {"id": "soc_percent", "name": "SOC %", "type": "numeric", "editable": True},
]
ZONE_COLUMNS = [
    {"id": "zone", "name": "Zone", "editable": False},
    {"id": "length_km", "name": "Length km", "type": "numeric", "editable": False},
    {"id": "fault_rate", "name": "Faults/km/yr", "type": "numeric", "editable": True},
]


def repair_time_label(distribution: str) -> str:
    """The repair time is a mean for exponential and a median for lognormal."""
    kind = "Median" if distribution == "lognormal" else "Mean"
    return f"{kind} repair time (h)"


# ---------------------------------------------------------------------------
# Small building blocks
# ---------------------------------------------------------------------------


def _field(label, component) -> html.Label:
    """Label above an input. label may be a string or a component."""
    return html.Label(
        [html.Span(label, className="field-label"), component], className="field"
    )


def _number(component_id: str, value, min_value=None, placeholder="") -> dcc.Input:
    return dcc.Input(
        id=component_id,
        type="number",
        value=value,
        step="any",
        min=min_value,
        placeholder=placeholder,
        debounce=True,  # evaluate on Enter/blur, not on every keystroke
        className="input",
    )


def _card(title: str, *children, class_name: str = "") -> html.Section:
    return html.Section(
        [html.H2(title, className="card-title"), *children],
        className=f"card {class_name}".strip(),
    )


def _table(component_id: str, columns: list) -> DataTable:
    """Editable table with its read-only columns greyed out."""
    return DataTable(
        id=component_id,
        columns=columns,
        data=[],
        editable=True,
        style_as_list_view=True,
        style_table={"overflowX": "auto"},
        style_cell={"fontFamily": "inherit", "fontSize": "13px", "padding": "4px"},
        style_header={"fontWeight": "600"},
        style_data_conditional=[
            {
                "if": {"column_editable": False},
                "color": "var(--muted)",
            }
        ],
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def _case_card(case_names: list[str], initial_case: str | None) -> html.Section:
    return _card(
        "Case",
        _field(
            "Case",
            dcc.Dropdown(
                id="case-select",
                options=case_names,
                value=initial_case,
                clearable=False,
                className="dropdown",
            ),
        ),
        _field(
            "Time step",
            dcc.Slider(
                id="time-step",
                min=0,
                max=0,
                step=1,
                value=0,
                tooltip={"placement": "bottom"},
            ),
        ),
    )


def _battery_card() -> html.Section:
    return _card(
        "Batteries",
        _field(
            "All batteries: SOC (% of usable range)",
            dcc.Slider(
                id="soc-all",
                min=0,
                max=100,
                step=1,
                value=50,
                marks={0: "0", 50: "50", 100: "100"},
                tooltip={"placement": "bottom"},
            ),
        ),
        _table("battery-table", BATTERY_COLUMNS),
        html.Small(id="battery-note", className="note"),
    )


def _fault_rate_card() -> html.Section:
    return _card(
        "Failure rates",
        _field(
            "All zones: faults/km/yr",
            _number(
                "fault-rate-all",
                None,
                min_value=0,
                placeholder="Type to fill every row",
            ),
        ),
        _table("zone-table", ZONE_COLUMNS),
    )


def _repair_card(defaults: Scenario) -> html.Section:
    return _card(
        "Repair and restoration",
        _field(
            "Repair time distribution",
            dcc.Dropdown(
                id="repair-distribution",
                options=list(REPAIR_DISTRIBUTIONS),
                value=defaults.repair_distribution,
                clearable=False,
                className="dropdown",
            ),
        ),
        html.Div(
            [
                _field(
                    html.Span(
                        repair_time_label(defaults.repair_distribution),
                        id="repair-time-label",
                    ),
                    _number("repair-time", defaults.repair_time_h, min_value=0),
                ),
                html.Div(
                    _field(
                        "Sigma (log h)",
                        _number("repair-sigma", defaults.repair_sigma, min_value=0),
                    ),
                    id="repair-sigma-field",
                ),
            ],
            className="grid-2",
        ),
        _field(
            "Switching time (h)",
            dcc.Slider(
                id="switching-time",
                min=0,
                max=4,
                step=0.25,
                value=defaults.switching_time_h,
                marks={h: str(h) for h in range(5)},
                tooltip={"placement": "bottom"},
            ),
        ),
        _field(
            "Islands",
            dcc.RadioItems(
                id="island-model",
                options=ISLAND_MODEL_OPTIONS,
                value=defaults.island_model,
                inline=True,
                className="segmented",
            ),
        ),
        html.P(
            "Shed: an island serves what its batteries and generators can cover "
            "and sheds the rest. Collapse: the whole island is lost at the first "
            "shortfall.",
            className="hint-text",
        ),
    )


def _sidebar(case_names: list[str], initial_case: str | None) -> html.Aside:
    return html.Aside(
        [
            _case_card(case_names, initial_case),
            _battery_card(),
            _fault_rate_card(),
            _repair_card(Scenario()),
            html.Div(id="status", className="status"),
        ],
        className="sidebar",
    )


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------


def _kpi_tiles() -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    html.Span(label, className="kpi-label"),
                    html.Span("-", id=component_id, className="kpi-value"),
                ],
                className="card kpi",
            )
            for component_id, label in KPI_TILES
        ],
        className="kpis",
    )


def _network_card() -> html.Section:
    return _card(
        "Network",
        _field(
            "Color zones by",
            dcc.RadioItems(
                id="color-by",
                options=[
                    {"label": label, "value": value}
                    for value, label in COLOR_BY_OPTIONS.items()
                ],
                value=next(iter(COLOR_BY_OPTIONS)),
                inline=True,
                className="segmented",
            ),
        ),
        dcc.Graph(
            id="network",
            className="network",
            responsive=True,
            config={"displaylogo": False, "scrollZoom": True},
        ),
        class_name="network-card",
    )


def _timeseries_card() -> html.Section:
    return _card(
        "EENS over the day",
        dcc.Graph(
            id="timeseries",
            className="timeseries",
            responsive=True,
            config={"displaylogo": False},
        ),
    )


def build_layout(case_names: list[str], initial_case: str | None) -> html.Div:
    return html.Div(
        className="app",
        children=[
            html.Header(
                [
                    html.H1("EENS explorer", className="title"),
                    html.Span(
                        "Expected Energy Not Served: the load lost to faults, "
                        "given repair times, switching and battery backup.",
                        className="header-sub",
                    ),
                ],
                className="app-header",
            ),
            html.Div(
                [
                    _sidebar(case_names, initial_case),
                    html.Main(
                        [_kpi_tiles(), _network_card(), _timeseries_card()],
                        className="main",
                    ),
                ],
                className="app-body",
            ),
        ],
    )
