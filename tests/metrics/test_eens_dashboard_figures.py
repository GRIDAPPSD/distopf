"""Tests for the EENS dashboard figures (distopf.metrics.dashboard.figures)."""

from __future__ import annotations

import pytest

pytest.importorskip("dash")  # distopf.metrics.dashboard needs Dash

from distopf.metrics.dashboard.figures import (  # noqa: E402
    COLOR_BY_OPTIONS,
    network_figure,
    timeseries_figure,
    zone_metric,
)
from distopf.metrics.dashboard.state import (  # noqa: E402
    default_scenario,
    evaluate,
    load_case_data,
)

CASE = "ieee123_eens"


@pytest.fixture(scope="module")
def case():
    data = load_case_data(CASE)
    scenario = default_scenario(data, fault_rate=0.2)
    frame = evaluate(data, scenario)
    return data, scenario, frame


def _trace(fig, name):
    return next(t for t in fig.data if t.name == name and t.mode == "markers")


def test_zone_metric_ens_if_faulted(case):
    data, scenario, frame = case
    row = frame.iloc[0]
    metric = zone_metric(data, row, scenario, "ens_if_faulted")
    assert sorted(metric) == data.inputs.zones.zones
    for zone, value in metric.items():
        assert value == pytest.approx(row[f"ens_fault_zone_{zone}"])


def test_zone_metric_risk_is_rate_times_length_times_ens(case):
    data, scenario, frame = case
    row = frame.iloc[3]
    metric = zone_metric(data, row, scenario, "risk")
    for zone, value in metric.items():
        expected = (
            scenario.fault_rate[zone]
            * data.inputs.zones.length[zone]
            * row[f"ens_fault_zone_{zone}"]
        )
        assert value == pytest.approx(expected)


def test_zone_metric_rejects_unknown_option(case):
    data, scenario, frame = case
    with pytest.raises(ValueError, match="color_by"):
        zone_metric(data, frame.iloc[0], scenario, "bogus")


def test_network_figure_switches_batteries_and_colorbar(case):
    data, scenario, frame = case
    fig = network_figure(data, frame.iloc[0], scenario, "risk")

    switches = data.branch_data[data.branch_data["type"] == "switch"]
    n_open = int((switches["status"] == "OPEN").sum())
    closed = _trace(fig, "Closed switch")
    tie = _trace(fig, "Open tie switch")
    assert len(closed.x) == len(switches) - n_open == 6
    assert len(tie.x) == n_open == 2
    assert all(name in " ".join(tie.text) for name in ("sw7", "sw8"))
    assert closed.showlegend is not False and tie.showlegend is not False

    battery = _trace(fig, "Battery")
    assert len(battery.x) == len(data.inputs.batteries) == 5
    assert any("bat_0" in text for text in battery.text)
    position = data.bus_data.set_index("id")[["longitude", "latitude"]]
    expected = position.loc[data.inputs.batteries["bus"]].to_numpy()
    assert list(zip(battery.x, battery.y)) == [tuple(xy) for xy in expected]

    buses = _trace(fig, "Buses")
    assert len(buses.x) == len(data.bus_data)
    assert buses.marker.colorbar.title.text == COLOR_BY_OPTIONS["risk"]

    zone_lines = [t for t in fig.data if t.name.startswith("Zone ")]
    assert len(zone_lines) == len(data.inputs.zones.zones)


def test_timeseries_figure_highlights_step(case):
    _, _, frame = case
    step = 5
    fig = timeseries_figure(frame, step)
    line = fig.data[0]
    assert list(line.x) == list(frame.index)
    selected = next(t for t in fig.data if t.name == "Selected step")
    assert list(selected.x) == [frame.index[step]]
    assert selected.y[0] == pytest.approx(frame["conditional"].iloc[step])
    assert fig.layout.yaxis.title.text == "EENS per fault (kWh)"
    assert fig.layout.xaxis.title.text == "Time step"
