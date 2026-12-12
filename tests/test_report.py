"""Static HTML report and the plots it relies on."""

import numpy as np
import pytest

import distopf as opf
from distopf.report import build_report_figures, render_report_html


@pytest.fixture(scope="module")
def single_step_result():
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    return case.run_opf("loss_min", control_variable="")


@pytest.fixture(scope="module")
def multi_step_result():
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_bat", n_steps=3)
    return case.run_opf("loss_min", control_variable="PQ")


def test_report_writes_one_tab_per_available_plot(single_step_result, tmp_path):
    path = single_step_result.report(tmp_path / "sub" / "report.html")

    text = path.read_text(encoding="utf-8")
    assert text.startswith("<!doctype html>")
    tabs = list(build_report_figures(single_step_result))
    assert tabs == ["Network", "Voltages", "Power Flows"]
    for tab in tabs:
        assert f">{tab}</button>" in text


def test_multi_step_report_adds_timeseries_and_device_tabs(multi_step_result):
    tabs = build_report_figures(multi_step_result)
    for tab in ["Timeseries", "Generators", "Batteries", "Schedules"]:
        assert tab in tabs


def test_plotlyjs_embedded_by_default_or_loaded_from_cdn(single_step_result):
    embedded = render_report_html(single_step_result)
    cdn = render_report_html(single_step_result, include_plotlyjs="cdn")
    cdn_tag = 'src="https://cdn.plot.ly/plotly-'
    assert cdn_tag in cdn
    assert cdn_tag not in embedded
    assert len(embedded) - len(cdn) > 1_000_000


def test_report_without_data_raises():
    with pytest.raises(RuntimeError, match="no data"):
        render_report_html(opf.PowerFlowResult())


def test_network_edge_traces_are_grouped_and_fixed_across_frames(multi_step_result):
    fig = multi_step_result.plot_network()
    n_branches = len(multi_step_result.case.branch_data)
    assert len(fig.data) < n_branches
    assert len(fig.frames) == 3
    assert all(len(frame.data) == len(fig.data) for frame in fig.frames)


def test_voltage_and_flow_tabs_lead_with_distance_profiles(single_step_result):
    tabs = build_report_figures(single_step_result)
    (voltages,) = tabs["Voltages"]
    assert voltages.layout.title.text == "Voltage vs Distance from Source"
    flows = tabs["Power Flows"]
    assert [fig.layout.title.text for fig in flows[:2]] == [
        "Active Line Flow vs Distance from Source",
        "Reactive Line Flow vs Distance from Source",
    ]
    assert len(flows) == 3  # plus the per-branch flow plot


def test_system_timeseries_slack_power_matches_flows(multi_step_result):
    fig = multi_step_result.plot_system_timeseries()
    p_trace = next(tr for tr in fig.data if tr.name == "Net Active Load")

    bus_data = multi_step_result.case.bus_data
    swing = bus_data.loc[bus_data.bus_type == "SWING", "id"]
    flows = multi_step_result.active_power_flows
    expected = flows.loc[flows.fb.isin(swing)].groupby("t")[["a", "b", "c"]].sum()
    np.testing.assert_allclose(p_trace.y, expected.sum(axis=1).to_numpy())


def test_system_totals_balance(multi_step_result):
    totals = multi_step_result.system_totals()
    assert len(totals) == 3
    expected_p = totals.slack_p + totals.generation_p + totals.battery_p - totals.load_p
    np.testing.assert_allclose(totals.loss_p, expected_p, atol=1e-12)
    expected_q = (
        totals.slack_q
        + totals.generation_q
        + totals.capacitor_q
        + totals.battery_q
        - totals.load_q
    )
    np.testing.assert_allclose(totals.loss_q, expected_q, atol=1e-12)
    # LinDist is lossless, so injections balance the load.
    np.testing.assert_allclose(totals.loss_p, 0, atol=1e-4)


def test_report_totals_in_kw_when_case_has_s_base(single_step_result):
    text = render_report_html(single_step_result, include_plotlyjs="cdn")
    assert "System totals (s_base = 1,000 kVA)" in text
    assert "<title>DistOPF Report — ieee13</title>" in text
    assert "-0.0<" not in text
    assert "<td>kW</td>" in text and "<td>kvar</td>" in text
    assert ">Net Active Load</th>" in text


def test_report_totals_in_pu_without_case(single_step_result):
    from dataclasses import replace

    text = render_report_html(
        replace(single_step_result, case=None), include_plotlyjs="cdn"
    )
    assert "<td>p.u.</td>" in text
    assert ">Load P</th>" in text
    assert "Net Active Load" not in text


def test_schedules_plot_handles_many_columns():
    import pandas as pd

    schedules = pd.DataFrame({"time": range(4)})
    for i in range(60):
        schedules[f"load_{i}"] = 1.0
    fig = opf.plot.plot_schedules(schedules)
    assert len(fig.data) == 60


def test_fbs_generator_names_match_opf_and_plot_as_categories():
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_30der")
    fbs = case.run_pf()
    opf_result = case.run_opf("loss_min", control_variable="PQ")
    # FBS names generators by their bus, as strings, like the OPF backends.
    columns = ["id", "name"]
    fbs_names = fbs.active_power_generation[columns].drop_duplicates()
    opf_names = opf_result.active_power_generation[columns].drop_duplicates()
    assert fbs_names.reset_index(drop=True).equals(opf_names.reset_index(drop=True))
    fig = fbs.plot_gens()
    assert all(isinstance(x, str) for x in fig.data[0].x)
