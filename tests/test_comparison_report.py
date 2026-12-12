"""Comparing several runs: table, comparison tabs, bus and system plots."""

import pytest

import distopf as opf
from distopf.report import comparison_table, comparison_tabs
from distopf.utils.results_comparison import compute_voltage_deltas, split_by_network


@pytest.fixture(scope="module")
def runs():
    base = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    lighter = opf.create_case(opf.CASES_DIR / "csv" / "ieee13").modify(load_mult=0.9)
    return {
        "base": base.run_opf("loss_min", control_variable=""),
        "load 0.9": lighter.run_opf("loss_min", control_variable=""),
    }


@pytest.fixture(scope="module")
def multi_step_runs():
    path = opf.CASES_DIR / "csv" / "ieee123_bat"
    base = opf.create_case(path, n_steps=3)
    lighter = opf.create_case(path, n_steps=3).modify(load_mult=0.9)
    return {
        "base": base.run_opf("loss_min", control_variable="PQ"),
        "load 0.9": lighter.run_opf("loss_min", control_variable="PQ"),
    }


def test_comparison_table_lists_runs_and_differences(runs):
    header, rows = comparison_table(runs, "base")
    assert header == ["Metric", "base (baseline)", "load 0.9"]
    by_name = {row[0]: row[1:] for row in rows}

    deltas = compute_voltage_deltas(runs["base"].voltages, runs["load 0.9"].voltages)
    assert by_name["Max |ΔV| vs baseline (p.u.)"] == ["–", f"{deltas['max']:.5f}"]
    assert by_name["Mean |ΔV| vs baseline (p.u.)"] == ["–", f"{deltas['mean']:.5f}"]

    # Less load means less power from the substation.
    base_p = runs["base"].system_totals().slack_p.mean()
    lighter_p = runs["load 0.9"].system_totals().slack_p.mean()
    expected = 100 * (lighter_p - base_p) / base_p
    assert by_name["Substation P change vs baseline (%)"] == ["–", f"{expected:+.2f}%"]
    assert by_name["Substation P change vs baseline (kW)"][1].startswith("-")


def test_baseline_can_be_any_run(runs):
    header, rows = comparison_table(runs, "load 0.9")
    assert header == ["Metric", "base", "load 0.9 (baseline)"]
    slack = {row[0]: row[1:] for row in rows}["Substation P change vs baseline (kW)"]
    assert slack[0].startswith("+") and slack[1] == "–"
    voltages = comparison_tabs(runs, "load 0.9")["Voltages"]()
    assert voltages[1].layout.title.text == "Voltage difference from load 0.9"


def test_runs_on_other_networks_are_left_out_of_profiles(runs):
    other = opf.create_case(opf.CASES_DIR / "csv" / "ieee34").run_pf()
    mixed = {**runs, "ieee34": other}
    same, skipped = split_by_network(mixed, "base")
    assert list(same) == ["base", "load 0.9"] and skipped == ["ieee34"]
    _, rows = comparison_table(mixed, "base")
    assert {row[0]: row[3] for row in rows}["Max |ΔV| vs baseline (p.u.)"] == "–"
    voltages = comparison_tabs(mixed, "base")["Voltages"]()
    assert {tr.name for tr in voltages[0].data} == {"base", "load 0.9"}


def test_comparison_tabs_overlay_runs(multi_step_runs):
    tabs = comparison_tabs(multi_step_runs, "base", t=1)
    assert "Network" in tabs and "Batteries" in tabs
    voltages = tabs["Voltages"]()
    assert {tr.name for tr in voltages[0].data} == {"base", "load 0.9"}
    assert len(voltages[0].frames) == 0  # drawn at t=1
    flows = tabs["Power Flows"]()
    assert flows[-1].layout.title.text == "base: P and Q on each branch"
    timeseries = tabs["Timeseries"]()[0]
    assert {tr.name for tr in timeseries.data} == {"base", "load 0.9"}
    batteries = tabs["Batteries"]()
    assert [fig.layout.title.text.split(":")[0] for fig in batteries] == [
        "base",
        "load 0.9",
    ]
    # Without t the profiles animate over time steps.
    assert len(comparison_tabs(multi_step_runs, "base")["Voltages"]()[0].frames) == 3


def test_comparison_tabs_primary_sets_branch_chart(runs):
    flows = comparison_tabs(runs, "base", primary="load 0.9")["Power Flows"]()
    assert flows[-1].layout.title.text == "load 0.9: P and Q on each branch"


def test_plot_bus_timeseries_single_and_compared(runs):
    case = runs["base"].case
    bus = int(case.bus_data.id.iloc[3])
    single = opf.plot_bus_timeseries(runs["base"], bus)
    compared = opf.plot_bus_timeseries(runs, bus)
    assert len(compared.data) == 2 * len(single.data)
    assert {tr.legendgroup for tr in compared.data} == {"base", "load 0.9"}
    assert compared.layout.title.text.endswith("runs compared")
    assert runs["base"].plot_bus(bus).layout.title.text == single.layout.title.text


def test_plot_system_timeseries_accepts_runs(multi_step_runs):
    fig = opf.plot_system_timeseries(multi_step_runs)
    assert {tr.name for tr in fig.data} == {"base", "load 0.9"}
    single = opf.plot_system_timeseries(multi_step_runs["base"])
    assert any(tr.name == "Net Active Load" for tr in single.data)


def test_comparison_report_html(runs, tmp_path):
    from distopf.report import render_report_html

    text = render_report_html(runs, include_plotlyjs="cdn", baseline="load 0.9")
    assert "<title>DistOPF Report — 2 runs compared</title>" in text
    assert "Runs compared" in text and "load 0.9 (baseline)" in text
    assert ">Voltages</button>" in text and ">Power Flows</button>" in text

    path = opf.write_report(runs, tmp_path / "compare.html", include_plotlyjs="cdn")
    assert "base (baseline)" in path.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="Baseline"):
        render_report_html(runs, baseline="missing")
    # A single-entry dict is a normal report.
    single = render_report_html({"only": runs["base"]}, include_plotlyjs="cdn")
    assert "Runs compared" not in single and "System totals" in single


def test_flow_profiles_are_labelled_in_pu_with_one_distance_title(runs):
    fig = runs["base"].plot_line_flow_vs_distance()
    assert fig.layout.yaxis.title.text == "Active Power (p.u.)"
    titles = [
        fig.layout[name].title.text for name in fig.layout if name.startswith("xaxis")
    ]
    assert [t for t in titles if t] == ["Hops from source"]


def test_bar_plots_use_categorical_bus_axes(runs):
    result = runs["base"]
    for fig in (result.plot_power_flows(), result.plot_gens()):
        assert all(
            fig.layout[name].type == "category"
            for name in fig.layout
            if name.startswith("xaxis")
        )


def test_network_plot_defaults(runs):
    fig = runs["base"].plot_network()
    assert fig.layout.dragmode == "pan"
    assert fig.layout.legend.orientation == "h"
    nodes = next(tr for tr in fig.data if tr.name == "Buses")
    assert nodes.marker.colorbar.title.text == "V (p.u.)"


def test_results_carry_case_name_and_run_label():
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    result = case.run_opf(
        "loss_min", control_variable="", wrapper="matrix", solver="OSQP"
    )
    assert result.case_name == "ieee13"
    assert result.run_label == "lindist/matrix/OSQP · loss_min · control none"
    assert (
        case.run_opf("loss_min").run_label == "lindist/pyomo · loss_min · case control"
    )
    exact = case.run_pf(solver="opendss", opf_result=result)
    assert exact.case_name == "ieee13"
    assert exact.run_label == "OPENDSS power flow of OPF setpoints"
    assert opf.PowerFlowResult(solver="x", result_type="opf").run_label == "opf (x)"


def test_run_opf_rejects_a_solver_that_cannot_solve_the_problem():
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    with pytest.raises(ValueError, match="cannot solve this QP problem"):
        case.run_opf("loss_min", control_variable="", wrapper="matrix", solver="HIGHS")
    # Unknown solvers are passed through to the wrapper unchanged.
    from distopf.api import _check_solver_supports

    _check_solver_supports("matrix", None, "loss_min", False, False, "NOT_LISTED")


def test_result_plot_methods_cover_the_plot_module(runs):
    base, lighter = runs["base"], runs["load 0.9"]
    fbs = base.case.run_pf()
    figures = [
        base.plot_loads(),
        base.compare_voltages(lighter),
        base.plot_voltage_differences(lighter),
        base.compare_power_flows(lighter, power_type="reactive"),
        fbs.plot_network(line_width="i2r"),
    ]
    assert all(len(fig.data) > 0 for fig in figures)
    with pytest.raises(ValueError, match="power_type"):
        base.compare_power_flows(lighter, power_type="apparent")
    with pytest.raises(RuntimeError, match="No generator results"):
        opf.PowerFlowResult().plot_gens_polar()
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_30der")
    gens = case.run_opf("loss_min", control_variable="PQ")
    assert len(gens.plot_gens_polar().data) > 0


def test_comparison_report_can_pin_profiles_to_a_time_step(multi_step_runs):
    from distopf.report import render_report_html

    animated = render_report_html(multi_step_runs, include_plotlyjs="cdn")
    pinned = render_report_html(multi_step_runs, include_plotlyjs="cdn", t=1)
    assert len(pinned) < len(animated)
