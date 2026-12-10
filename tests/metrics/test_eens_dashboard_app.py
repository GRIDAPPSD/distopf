"""EENS dashboard: layout ids, callback bodies and the CLI command."""

import pytest

pytest.importorskip("dash")

import plotly.graph_objects as go  # noqa: E402
from click.testing import CliRunner  # noqa: E402
from dash import no_update  # noqa: E402

from distopf.cli import distopf  # noqa: E402
from distopf.metrics.dashboard import app as app_module  # noqa: E402
from distopf.metrics.dashboard import create_app  # noqa: E402
from distopf.metrics.dashboard.state import (  # noqa: E402
    default_scenario,
    evaluate,
    load_case_data,
)

CASE = "ieee123_eens"


def component_ids(component) -> set:
    """Every id in a Dash component tree."""
    ids = set()
    if getattr(component, "id", None) is not None:
        ids.add(component.id)
    children = getattr(component, "children", None)
    if not isinstance(children, (list, tuple)):
        children = [children]
    for child in children:
        if hasattr(child, "to_plotly_json"):
            ids |= component_ids(child)
    return ids


@pytest.fixture
def blank_figures(monkeypatch):
    """Keep tests independent of the figure implementation."""
    monkeypatch.setattr(app_module, "network_figure", lambda *args: go.Figure())
    monkeypatch.setattr(app_module, "timeseries_figure", lambda *args: go.Figure())


@pytest.fixture(scope="module")
def case_view():
    return app_module.load_case_view(CASE)


def default_inputs(case_view):
    """update_view arguments for the default scenario at step 0."""
    battery_data, zone_data = case_view[0], case_view[1]
    return dict(
        case_name=CASE,
        step=0,
        battery_data=battery_data,
        zone_data=zone_data,
        repair_distribution="exponential",
        repair_time_h=4.0,
        repair_sigma=0.8,
        switching_time_h=0.5,
        island_model="shed",
        color_by="ens_if_faulted",
        timeseries_metric="step_risk",
    )


def test_create_app_layout_has_key_components():
    app = create_app(CASE)
    ids = component_ids(app.layout)
    expected = {
        "case-select",
        "time-step",
        "soc-all",
        "battery-table",
        "fault-rate-all",
        "zone-table",
        "repair-distribution",
        "repair-time",
        "repair-sigma",
        "switching-time",
        "island-model",
        "kpi-conditional",
        "kpi-annualized",
        "kpi-step-risk",
        "kpi-day-risk",
        "kpi-feeder-km",
        "kpi-faults-per-year",
        "tabs",
        "math",
        "color-by",
        "network",
        "timeseries-metric",
        "timeseries",
        "status",
    }
    assert expected <= ids


def test_create_app_rejects_unknown_case():
    with pytest.raises(ValueError, match="Unknown EENS case"):
        create_app("not_a_case")


def test_case_change_fills_tables_and_time_steps(case_view):
    battery_data, zone_data, note, step_max, marks, step, feeder_km = case_view
    assert [row["device"] for row in battery_data] == [f"bat_{i}" for i in range(5)]
    assert len(zone_data) == 7
    zone_km = sum(row["length_km"] for row in zone_data)
    assert float(feeder_km.replace(",", "")) == pytest.approx(zone_km, abs=0.1)
    assert note == ""
    assert step_max == 23 and step == 0
    assert 0 in marks
    # Rows start at the case's default scenario.
    scenario = default_scenario(load_case_data(CASE))
    assert battery_data[0]["soc_percent"] == scenario.soc_percent["bat_0"]
    assert zone_data[0]["fault_rate"] == scenario.fault_rate[zone_data[0]["zone"]]


def test_fill_column_sets_every_row(case_view):
    filled = app_module.fill_column(case_view[1], "fault_rate", 0.3)
    assert [row["fault_rate"] for row in filled] == [0.3] * 7
    assert filled[0]["zone"] == case_view[1][0]["zone"]
    assert app_module.fill_column(case_view[1], "fault_rate", None) is no_update


def test_scenario_from_inputs_maps_rows(case_view):
    battery_data = app_module.fill_column(case_view[0], "soc_percent", 80)
    battery_data[1] = {**battery_data[1], "soc_percent": 20}
    zone_data = app_module.fill_column(case_view[1], "fault_rate", 0.2)
    scenario = app_module.scenario_from_inputs(
        battery_data, zone_data, "lognormal", 3.0, 0.5, 1.0, "collapse"
    )
    expected_soc = {f"bat_{i}": 80.0 for i in range(5)} | {"bat_1": 20.0}
    assert scenario.soc_percent == expected_soc
    assert scenario.fault_rate == {zone: 0.2 for zone in range(1, 8)}
    assert scenario.repair_distribution == "lognormal"
    assert (scenario.repair_time_h, scenario.repair_sigma) == (3.0, 0.5)
    assert scenario.switching_time_h == 1.0
    assert scenario.island_model == "collapse"


def test_update_view_kpis_match_evaluate(case_view, blank_figures):
    inputs = default_inputs(case_view) | {"step": 5}
    kpis = app_module.update_view(**inputs)
    data = load_case_data(CASE)
    frame = evaluate(data, default_scenario(data))
    row = frame.iloc[5]
    assert kpis[:4] == (
        app_module.format_kwh(row["step_risk"]),
        app_module.format_kwh(frame["step_risk"].sum()),
        app_module.format_kwh(row["annualized"]),
        app_module.format_kwh(row["conditional"]),
    )
    # Default scenario: 0.1 faults/km/yr in every zone.
    total_km = sum(data.inputs.zones.length.values())
    assert float(kpis[4].replace(",", "")) == pytest.approx(0.1 * total_km, abs=0.01)
    assert isinstance(kpis[5], go.Figure) and isinstance(kpis[6], go.Figure)
    assert kpis[7].className == "math-panel"
    assert kpis[9] == "status"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"repair_time_h": 0}, "repair_time_h"),
        ({"repair_time_h": None}, "Repair time is empty"),
        ({"switching_time_h": None}, "Switching time is empty"),
    ],
)
def test_invalid_input_shows_message(case_view, blank_figures, change, message):
    outputs = app_module.update_view(**(default_inputs(case_view) | change))
    assert outputs[:8] == (no_update,) * 8
    assert message in outputs[8]
    assert outputs[9] == "status error"


def test_invalid_table_cell_shows_message(case_view, blank_figures):
    zone_data = [dict(row) for row in case_view[1]]
    zone_data[2]["fault_rate"] = None
    battery_data = app_module.fill_column(case_view[0], "soc_percent", 150)
    outputs = app_module.update_view(
        **(default_inputs(case_view) | {"zone_data": zone_data})
    )
    assert "Fault rate of zone" in outputs[8]
    outputs = app_module.update_view(
        **(default_inputs(case_view) | {"battery_data": battery_data})
    )
    assert "between 0 and 100" in outputs[8]


def test_sigma_only_shown_for_lognormal():
    label, style = app_module.repair_fields("lognormal")
    assert label.startswith("Median") and style == {}
    label, style = app_module.repair_fields("exponential")
    assert label.startswith("Mean") and style == {"display": "none"}


def test_eens_dashboard_command_is_registered():
    result = CliRunner().invoke(distopf, ["eens-dashboard", "--help"])
    assert result.exit_code == 0
    assert "--no-browser" in result.output


def test_eens_dashboard_command_rejects_unknown_case():
    result = CliRunner().invoke(distopf, ["eens-dashboard", "nope", "--no-browser"])
    assert result.exit_code != 0
    assert "Unknown EENS case" in result.output
