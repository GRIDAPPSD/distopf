"""Dash dashboard: actions, figures, and callback wiring."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("dash")

import distopf as opf  # noqa: E402
from distopf.api import formulation_wrappers  # noqa: E402
from distopf.dashboard import create_app  # noqa: E402
from distopf.dashboard.cancellable import RunCancelled  # noqa: E402
from distopf.dashboard.app import (  # noqa: E402
    DashboardState,
    load_case,
    override_note,
    resolve_case_source,
    run_case,
)
from distopf.dashboard.figures import (  # noqa: E402
    bus_positions,
    network_figure,
    selection_trace_index,
)
from distopf.dashboard.layout import summary_content  # noqa: E402
from distopf.plot import (  # noqa: E402
    MIN_BUS_SPACING,
    REGULATOR_GAP,
    _separate_regulator_buses,
    plot_regulator_taps,
)
from distopf.report import (  # noqa: E402
    report_tabs,
    case_summary_rows,
    key_results,
    run_rows,
    solver_rows,
    summary_rows,
    totals_table,
    voltage_violations,
)


@pytest.fixture(autouse=True)
def solve_in_test_process(monkeypatch):
    """Run solves in-process: a child process per run would slow every test."""

    def run(job, cancelled, log):
        return job()

    monkeypatch.setattr("distopf.dashboard.app.run_in_subprocess", run)


@pytest.fixture(scope="module")
def battery_case_and_result():
    case = load_case(resolve_case_source("ieee123_bat", None), 0, 3)
    return case, run_case(case, "opf", "loss_min", "PQ", "lindist", "pyomo")


def test_formulation_wrappers_lists_default_first():
    options = formulation_wrappers()
    assert options["lindist"][0] == "pyomo"
    assert set(options["lindist"]) == {"pyomo", "matrix", "cvxpy"}
    assert options["sdp"] == ["cvxpy"]


def test_case_name_comes_from_source_path():
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    assert case.name == "ieee13"
    assert case.copy().name == "ieee13"


def test_typed_path_wins_over_builtin(tmp_path):
    assert resolve_case_source("ieee13", f"  {tmp_path}  ") == tmp_path
    assert resolve_case_source("ieee13", "") == opf.CASES_DIR / "csv" / "ieee13"
    with pytest.raises(ValueError, match="Choose a built-in case"):
        resolve_case_source(None, None)


def test_load_case_applies_only_given_modifications():
    source = opf.CASES_DIR / "csv" / "ieee13"
    base = load_case(source)
    scaled = load_case(source, modifications={"load_mult": 2.0, "v_min": None})
    assert scaled.bus_data.pl_a.sum() == pytest.approx(2 * base.bus_data.pl_a.sum())
    assert scaled.bus_data.v_min.equals(base.bus_data.v_min)


def test_power_flow_run_keeps_case():
    case = load_case(resolve_case_source("ieee13", None))
    result = run_case(case, "pf")
    assert result.case is case
    assert result.voltages is not None


def test_network_figure_has_selection_ring_and_no_frames(battery_case_and_result):
    case, result = battery_case_and_result
    fig = network_figure(case, result, t=1, selected_xy=(0.1, 0.2))
    assert len(fig.frames) == 0
    ring = fig.data[selection_trace_index(fig)]
    assert ring.name == "Selected bus"
    assert ring is fig.data[-1]  # last trace = drawn above every other layer
    assert tuple(ring.x) == (0.1,) and tuple(ring.y) == (0.2,)
    assert set(bus_positions(fig)) == set(case.bus_data.id)


def test_bus_detail_rows_follow_devices_at_bus(battery_case_and_result):
    case, result = battery_case_and_result
    battery_bus = int(result.soc.id.iloc[0])
    titles = [
        a.text for a in opf.plot_bus_timeseries(result, battery_bus).layout.annotations
    ]
    assert titles[0] == "Voltage"
    assert "Battery SOC" in titles

    swing = int(case.bus_data.loc[case.bus_data.bus_type == "SWING", "id"].iloc[0])
    swing_titles = [
        a.text for a in opf.plot_bus_timeseries(result, swing).layout.annotations
    ]
    assert swing_titles == ["Voltage"]


def _texts(component, kind: str) -> list[str]:
    """Text of every ``kind`` (e.g. ``"Caption"``) in a Dash component tree."""
    found = []
    if getattr(component, "_type", None) == kind:
        found.append(str(component.children))
    children = getattr(component, "children", None)
    for child in children if isinstance(children, list) else [children]:
        if child is not None and not isinstance(child, str):
            found += _texts(child, kind)
    return found


def test_summary_tab_layout_before_and_after_run(battery_case_and_result):
    case, result = battery_case_and_result
    before = summary_content(case, None)
    assert _texts(before, "Caption") == ["Run metrics", "Solver", "Case summary"]
    assert _texts(before, "Summary")[0].startswith(f"{case.name} · ")
    assert (
        not _texts(before, "Div") or "metric" not in str(before).split("className")[0]
    )

    after = summary_content(case, result, "physical")
    assert _texts(after, "Caption") == [
        "System totals (s_base = 1,000 kVA)",
        "Run metrics",
        "OPF",
        "Case summary",
    ]
    labels = [c for c in _texts(after, "Span") if c in dict(key_results(result))]
    assert "Status" in labels and "Voltage violations" in labels
    # The case summary starts collapsed.
    assert not getattr(after.children[-1], "open", False)

    exact = summary_content(case, case.run_pf(opf_result=result))
    assert _texts(exact, "Caption")[-3:] == [
        "OPF",
        "Exact power flow (FBS)",
        "Case summary",
    ]


def test_system_totals_in_kw_are_not_scaled_twice(battery_case_and_result):
    case, result = battery_case_and_result
    table = totals_table(result)
    row = next(r for r in table.rows if r[0] == "Load P")
    nominal_kw = (
        case.bus_data[["pl_a", "pl_b", "pl_c"]].sum().sum()
        * case.bus_data.s_base.iloc[0]
        / 1e3
    )
    # Dashboard path: the result stays in p.u., the table scales it once.
    mean = float(row[3].replace(",", ""))
    assert mean < 2 * nominal_kw
    # The other tabs convert once, too: kW = p.u. * s_base / 1e3.
    from distopf.dashboard.units import to_physical_units

    physical = to_physical_units(result)
    scale = case.bus_data.s_base.iloc[0] / 1e3
    assert physical.active_power_generation["a"].dropna().to_numpy() == pytest.approx(
        result.active_power_generation["a"].dropna().to_numpy() * scale
    )


def test_totals_table_has_energy_mw_switch_and_muted_rows(battery_case_and_result):
    case, result = battery_case_and_result
    table = totals_table(result)
    assert table.header == ["Quantity", "Unit", "Min", "Mean", "Max", "Energy"]
    load = next(r for r in table.rows if r[0] == "Load P")
    totals = result.system_totals()
    expected_kwh = (
        totals["load_p"].sum() * case.delta_t * case.bus_data.s_base.iloc[0] / 1e3
    )
    shown, unit = load[-1].rsplit(" ", 1)
    factor = 1e3 if unit == "MWh" else 1.0
    assert float(shown.replace(",", "")) * factor == pytest.approx(
        expected_kwh, rel=1e-2
    )
    assert all(row[1] in ("kW", "kvar", "MW", "Mvar") for row in table.rows)
    assert all(table.rows[i][0] for i in table.muted)  # muted rows exist by index


def test_run_metrics_report_losses_peak_soc_and_horizon(battery_case_and_result):
    case, result = battery_case_and_result
    rows = dict(run_rows(result))
    assert rows["Time horizon"] == "00:00 – 02:00, 1 h"
    assert rows["Voltage range (p.u.)"].count("–") == 1
    assert "% of load energy" in rows["Total losses"] and "kWh" in rows["Total losses"]
    assert " at " in rows["Peak substation demand"]
    assert "→" in rows["Battery SOC (start → end)"]
    assert "Step range" not in rows


def test_voltage_violations_count_against_case_limits(battery_case_and_result):
    case, result = battery_case_and_result
    assert voltage_violations(result) == 0
    tight = result.voltages.copy()
    tight["a"] = tight["a"].fillna(1.0) * 0 + 2.0  # every phase-a voltage too high
    from dataclasses import replace

    count = voltage_violations(replace(result, voltages=tight))
    assert count >= len(tight)


def test_exact_toggle_and_checkbox_stay_in_sync():
    client = create_app().server.test_client()
    to_checkbox = _post_callback(
        client, "show-exact.value", ["exact"], [[]], ["result-view.value"]
    )
    assert to_checkbox["show-exact"]["value"] == ["exact"]
    unchanged = _post_callback(
        client, "show-exact.value", ["exact"], [["exact"]], ["result-view.value"]
    )
    assert unchanged == {}


def test_case_summary_counts_devices_and_nominal_totals(battery_case_and_result):
    case, _ = battery_case_and_result
    rows = dict(case_summary_rows(case))
    assert rows["Buses"] == str(len(case.bus_data))
    assert rows["Batteries"] == str(len(case.bat_data))
    assert rows["Branches"].startswith(str(len(case.branch_data)))
    kw = float(rows["Nominal load P (kW)"].replace(",", ""))
    s_base_kva = case.bus_data.s_base.iloc[0] / 1e3
    pl = case.bus_data[["pl_a", "pl_b", "pl_c"]].sum().sum()
    assert kw == pytest.approx(pl * s_base_kva, rel=1e-3)
    assert "Battery energy capacity (kWh)" in rows
    assert "Nominal load P (p.u.)" in dict(case_summary_rows(case, per_unit=True))


def test_solver_rows_report_status_time_and_iterations(battery_case_and_result):
    _, result = battery_case_and_result
    rows = dict(solver_rows(result))
    assert rows["Status"] == "optimal"
    assert rows["Solve time"].endswith(" s")
    assert int(rows["Iterations"]) > 0  # parsed from the IPOPT log


LOAD_OR_RUN = "..version.data...status.children...case-dirty.data"


def _post_callback(client, output_prefix, inputs, state, changed, input_id=""):
    """Call one Dash callback through its HTTP endpoint, as the browser would."""
    dependencies = client.get("/_dash-dependencies").get_json()
    dep = next(
        d
        for d in dependencies
        if output_prefix in d["output"]
        and (not input_id or any(input_id in str(i["id"]) for i in d["inputs"]))
    )
    outputs = []
    for item in dep["output"].strip(".").split("..."):
        component_id, prop = item.split(".", 1)
        outputs.append({"id": component_id, "property": prop.split("@")[0]})
    is_multi_output = dep["output"].startswith("..")

    def values(specs, given):
        # A wildcard (ALL) input is sent as a list of {id, property, value} items.
        return [
            value
            if isinstance(value, list) and value and isinstance(value[0], dict)
            else {"id": spec["id"], "property": spec["property"], "value": value}
            for spec, value in zip(specs, given)
        ]

    payload = {
        "output": dep["output"],
        "outputs": outputs if is_multi_output else outputs[0],
        "inputs": values(dep["inputs"], inputs),
        "state": values(dep["state"], state),
        "changedPropIds": changed,
    }
    response = client.post("/_dash-update-component", json=payload)
    assert response.status_code == 200
    return response.get_json()["response"]


def _press(
    client,
    button,
    case_fields,
    case_dirty=False,
    version=0,
    view="opf",
    run_name="",
    replace=(),
):
    """Press Load or Run with the given case form fields and default run options."""
    # analysis, objective, gen-control, bat-control, formulation, wrapper,
    # cap-control, reg-control, solver, pf-solver, show-exact, exact-method, target,
    # run-name, replace-run
    show_exact = [] if view == "opf" else ["exact"]
    run_options = [
        *["opf", "loss_min", ["P", "Q"], ["P"], "lindist", "pyomo", [], [], "", "fbs"],
        *[show_exact, "fbs" if view == "opf" else view, None, run_name, list(replace)],
    ]
    clicks = [1, None] if button == "load" else [None, 1]
    return _post_callback(
        client,
        LOAD_OR_RUN,
        clicks,
        [*case_fields, *run_options, version, case_dirty],
        [f"{button}-button.n_clicks"],
    )


def _case_fields(name, n_steps=1, path=None):
    # builtin, path, start, n_steps, delta_t, load_mult, gen_mult, v_min, v_max,
    # v_swing, cvr_p, cvr_q, enable, start_soc
    enabled = ["schedule", "gen", "bat", "cap", "reg"]
    return [
        *[name, path, 0, n_steps, 1, None, None, None, None, None, None, None],
        *[enabled, None],
    ]


def test_run_button_loads_and_solves_case():
    app = create_app()
    response = _press(app.server.test_client(), "run", _case_fields("ieee13"))

    assert response["version"]["data"] == 1
    assert response["status"]["children"].startswith("Loaded ieee13 (1 steps).")
    assert response["case-dirty"]["data"] is False
    assert app.state.result is not None and app.state.result.converged


def test_run_reloads_case_after_form_edits():
    app = create_app()
    client = app.server.test_client()
    _press(client, "load", _case_fields("ieee123_30der", n_steps=1))

    # The user changes Steps to 3 and presses Run without pressing Load.
    _press(client, "run", _case_fields("ieee123_30der", n_steps=3), case_dirty=True)

    assert app.state.case.n_steps == 3
    assert app.state.result.voltages["t"].nunique() == 3


def test_run_keeps_preloaded_case_when_form_untouched():
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13").modify(load_mult=0.9)
    app = create_app(case=case)
    _press(app.server.test_client(), "run", _case_fields(None), case_dirty=False)

    assert app.state.case is case
    assert app.state.result.case.name == case.name


def test_failed_load_reports_error_instead_of_raising():
    app = create_app()
    client = app.server.test_client()
    response = _press(client, "load", _case_fields("ieee13", path="does/not/exist"))

    assert response["status"]["children"] == ""  # errors stay out of the sidebar
    assert app.state.case is None
    assert app.state.run_failure == "failed" and app.state.open_log_tab
    assert "Path does not exist" in app.state.solver_log.text()


def test_summary_tab_renders_when_several_inputs_change_at_once():
    # On page load Dash sends one call with the tab, time step and version all
    # changed; the selection-only shortcut must not swallow it.
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    client = create_app(case=case).server.test_client()
    response = _post_callback(
        client,
        "tab-content.children",
        ["Summary", None, 0, 1, "pu", "total"],
        [[], "fbs"],
        ["time-step.value", "result-tabs.value", "version.data"],
    )
    content = response["tab-content"]["children"]
    assert "Run metrics" in str(content)  # the summary rendered, not skipped
    assert "Case summary" in str(content)


def test_bus_change_does_not_rebuild_other_tabs(battery_case_and_result):
    case, result = battery_case_and_result
    client = create_app(case=case, result=result).server.test_client()
    response = _post_callback(
        client,
        "tab-content.children",
        ["Power Flows", 12, 0, 1, "pu", "total"],
        [[], "fbs"],
        ["bus-select.value"],
    )
    assert response == {}


def test_override_note_shows_uniform_case_value():
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    assert override_note(case, "v_swing") == ("case: 1.0001", "note", "")
    assert override_note(case, "cvr_p") == ("case: 0", "note", "")
    assert override_note(None, "cvr_p") == ("", "note", "")


def test_override_note_warns_on_mixed_values():
    case = opf.create_case(opf.CASES_DIR / "csv" / "epri_j1")
    text, css_class, tooltip = override_note(case, "cvr_p")
    assert text == "⚠ mixed 0–0.8"
    assert css_class == "note warning"
    assert "replaces all" in tooltip


def test_override_note_warns_when_swing_phases_differ():
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    swing = case.bus_data.bus_type == "SWING"
    case.bus_data.loc[swing, "v_b"] = 1.02
    assert override_note(case, "v_swing")[0] == "⚠ mixed 1.0001–1.02"


def test_load_case_applies_cvr_override_and_disable_flags():
    source = opf.CASES_DIR / "csv" / "ieee123_bat"
    case = load_case(source, modifications={"cvr_p": 0.6}, disable=["bat", "cap"])
    assert (case.bus_data.cvr_p == 0.6).all()
    assert override_note(case, "cvr_p")[0] == "case: 0.6"
    assert case.bat_data is None or len(case.bat_data) == 0
    assert case.cap_data is None or len(case.cap_data) == 0


def test_solver_options_start_with_wrapper_default():
    from distopf.dashboard.layout import solver_options

    options = solver_options("pyomo", "QP")
    assert options[0] == {"label": "Default (IPOPT)", "value": ""}
    assert all(o["value"] for o in options[1:])


def test_solver_options_grey_out_unsupported_solvers():
    from distopf.dashboard.layout import solver_options

    milp = solver_options("pyomo", "MILP")
    assert milp[0]["disabled"] is True  # default ipopt cannot do MILP
    assert milp[0]["label"] == "Default (IPOPT) (no MILP)"
    # The matrix MI path lets CVXPY pick a solver, so its default stays usable.
    assert not solver_options("matrix", "MILP")[0].get("disabled")


def test_run_case_passes_power_flow_solver():
    case = load_case(resolve_case_source("ieee13", None))
    fbs = run_case(case, "pf", pf_solver="fbs")
    assert fbs.solver == "fbs"
    with pytest.raises(ValueError, match="Unknown power flow solver"):
        run_case(case, "pf", pf_solver="nope")


def test_run_case_passes_opf_solver_only_when_set():
    case = load_case(resolve_case_source("ieee13", None))
    default = run_case(case, "opf", "loss_min", "", "lindist", "pyomo", solver="")
    assert default.solver == "ipopt"
    with pytest.raises(RuntimeError):
        run_case(case, "opf", "loss_min", "", "lindist", "pyomo", solver="nope")


def test_matrix_result_reports_requested_solver():
    case = load_case(resolve_case_source("ieee13", None))
    result = run_case(case, "opf", "loss_min", "", "lindist", "matrix", solver="OSQP")
    assert result.solver == "osqp"


def test_run_can_show_exact_power_flow_of_opf_setpoints():
    app = create_app()
    client = app.server.test_client()
    response = _press(client, "run", _case_fields("ieee13"), view="fbs")

    assert app.state.opf_result.result_type == "opf"
    assert app.state.result is app.state.exact_results["fbs"]
    assert app.state.result.solver == "fbs"
    assert "Exact fbs" in response["status"]["children"]


def test_switching_view_reuses_cached_results():
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    app = create_app(case=case)
    state = app.state
    state.opf_result = state.result = run_case(case, "opf", "loss_min", "", "lindist")

    state.show("fbs")
    exact = state.result
    state.show("opf")
    assert state.result is state.opf_result
    state.show("fbs")
    assert state.result is exact  # not re-solved


def test_header_names_exact_view():
    from distopf.dashboard.layout import header_status

    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    result = case.run_pf()
    text, css_class = header_status(case, result, "Exact FBS power flow")
    assert text.startswith("ieee13 · Exact FBS power flow")
    assert css_class == "chip ok"


@pytest.fixture(scope="module")
def two_ieee13_runs():
    base = load_case(resolve_case_source("ieee13", None))
    heavy = load_case(
        resolve_case_source("ieee13", None), modifications={"load_mult": 0.9}
    )
    return (
        base,
        run_case(base, "opf", "loss_min", "", "lindist", "pyomo"),
        run_case(heavy, "opf", "loss_min", "", "lindist", "pyomo"),
    )


def test_comparison_summary_warns_about_other_networks(two_ieee13_runs):
    from distopf.dashboard.layout import comparison_summary

    case, base, _ = two_ieee13_runs
    other = run_case(load_case(resolve_case_source("ieee34", None)), "pf")
    runs = {"Current": base, "ieee34": other}
    warnings = [
        c
        for c in comparison_summary(case, "ieee13", runs, "Current")
        if getattr(c, "className", "") == "note warning"
    ]
    assert "ieee34" in warnings[0].children


def test_target_objective_runs_with_target_text():
    case = load_case(resolve_case_source("ieee13", None))
    result = run_case(
        case, "opf", "target_p_total", "", "lindist", "matrix", target="3.0"
    )
    assert result.converged
    with pytest.raises(ValueError, match="needs a target"):
        run_case(case, "opf", "target_p_total", "", "lindist", "matrix", target="")


def test_line_width_by_current_and_losses():
    from distopf.dashboard.layout import line_width_options
    from distopf.plot import branch_current_values

    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    result = case.run_pf()
    losses = branch_current_values(
        case.branch_data, result.currents, result.current_angles, "i2r", ["a", "b", "c"]
    )
    # Series I^H R I losses match the active power balance of the FBS solution.
    loss_p = float(result.system_totals().loss_p.iloc[0])
    assert losses.value.sum() == pytest.approx(loss_p, rel=1e-4)

    for quantity in ("i", "i2r", "i2x"):
        fig = opf.plot_network(case, result=result, line_width=quantity)
        assert "Line width" in fig.layout.title.text

    with_currents = {o["value"]: o["disabled"] for o in line_width_options(result)[2:]}
    assert with_currents == {"i": False, "i2r": False, "i2x": False}
    opf_result = case.run_opf("loss_min", control_variable="")
    assert all(o["disabled"] for o in line_width_options(opf_result)[2:])
    with pytest.raises(ValueError, match="needs a result with currents"):
        opf.plot_network(case, result=opf_result, line_width="i2r")


def test_browse_sets_the_case_source(monkeypatch):
    from distopf.dashboard import app as dashboard_app

    chosen = str(opf.CASES_DIR / "csv" / "ieee13")
    monkeypatch.setattr(dashboard_app, "ask_case_path", lambda kind: chosen)
    client = create_app().server.test_client()
    response = _post_callback(
        client,
        "case-path.data",
        [1, None, None, "ieee34"],
        [None],
        ["browse-folder.n_clicks"],
    )
    assert response["case-path"]["data"] == chosen
    assert response["case-builtin"]["value"] is None  # browsing replaces built-in


def test_browse_reports_when_no_dialog_can_open(monkeypatch):
    from distopf.dashboard import app as dashboard_app

    def no_display(kind):
        raise RuntimeError("Cannot open a file dialog on the dashboard server")

    monkeypatch.setattr(dashboard_app, "ask_case_path", no_display)
    client = create_app().server.test_client()
    response = _post_callback(
        client,
        "case-path.data",
        [None, 1, None, None],
        [None],
        ["browse-file.n_clicks"],
    )
    status = response["status"]["children"]["props"]
    assert status["className"] == "error"
    assert "Cannot open a file dialog" in status["children"]


# ---------------------------------------------------------------------------
# Dashboard polish: units, steps, enable boxes, SOC, errors, downloads
# ---------------------------------------------------------------------------


def test_step_fields_stay_linked():
    client = create_app().server.test_client()

    def link(start, n_steps, end, changed):
        response = _post_callback(
            client, "n-steps.value", [start, n_steps, end], [], [f"{changed}.value"]
        )
        return response.get("n-steps", {}).get("value"), response.get(
            "end-step", {}
        ).get("value")

    # End step is the last step included: start 12 with 4 steps ends at 15.
    assert link(12, 4, 0, "n-steps") == (None, 15)
    assert link(12, 1, 15, "end-step") == (4, 15)
    assert link(12, 1, 5, "end-step") == (1, 12)  # never before the start


def test_load_case_sets_time_resolution_and_start_soc():
    case = load_case(
        resolve_case_source("ieee123_bat", None), 0, 4, delta_t=0.5, start_soc=30
    )
    assert case.delta_t == 0.5
    assert (case.bat_data["start_soc"] == 0.3).all()
    with pytest.raises(ValueError, match="between 0 and 100"):
        load_case(resolve_case_source("ieee123_bat", None), start_soc=130)


def test_run_case_sets_battery_and_generator_control():
    case = load_case(resolve_case_source("ieee123_bat", None), 0, 2)
    before = case.bat_data["control_variable"].copy()
    result = run_case(
        case, "opf", "loss_min", "Q", "lindist", "pyomo", battery_control="PQ"
    )
    assert (result.case.bat_data["control_variable"] == "PQ").all()
    assert (result.case.gen_data["control_variable"] == "Q").all()
    assert (case.bat_data["control_variable"] == before).all()  # case unchanged


def test_control_checkboxes_map_to_control_codes():
    from distopf.dashboard.layout import control_code, disabled_options, result_view

    assert control_code([]) == ""
    assert control_code(["Q", "P"]) == "PQ"
    assert disabled_options(["gen", "cap"]) == ["schedule", "bat", "reg"]
    assert result_view([], "opendss") == "opf"
    assert result_view(["exact"], "opendss") == "opendss"


def test_power_flow_summary_shows_dash_for_status_and_step_range():
    case = load_case(resolve_case_source("ieee123_bat", None), 12, 4)
    rows = dict(summary_rows(case.run_pf()))
    assert rows["Status"] == "converged"
    assert rows["Time horizon"] == "12:00 – 15:00, 1 h"
    assert "Time steps" not in rows
    opf_rows = dict(summary_rows(run_case(case, "opf", "loss_min", "", "lindist")))
    assert opf_rows["Status"] == "optimal"


def test_infeasible_run_is_logged_not_shown_in_the_sidebar():
    app = create_app()
    client = app.server.test_client()
    fields = _case_fields("ieee13")
    fields[5] = 100  # load multiplier far beyond what the network can serve
    response = _press(client, "run", fields)
    assert response["status"]["children"] == ""
    assert app.state.run_failure == "infeasible"
    assert not app.state.open_log_tab  # infeasible is expected: no forced tab switch
    assert "Running OPF" in app.state.solver_log.text()
    assert "infeasible" in app.state.solver_log.text().lower()


def test_physical_units_scale_voltages_and_power():
    from distopf.dashboard.units import (
        relabel_units,
        to_physical_units,
    )

    case = load_case(resolve_case_source("ieee13", None))
    result = case.run_pf()
    physical = to_physical_units(result)
    base_kv = case.bus_data.set_index("id")["v_ln_base"] / 1e3
    first = result.voltages.iloc[0]
    assert physical.voltages.iloc[0]["a"] == pytest.approx(
        first["a"] * base_kv[first["id"]]
    )
    s_base_kva = case.bus_data["s_base"].iloc[0] / 1e3
    flows = result.active_power_flows.a
    assert physical.active_power_flows.a.iloc[0] == pytest.approx(
        flows.iloc[0] * s_base_kva
    )
    assert result.voltages.iloc[0]["a"] == first["a"]  # original untouched

    fig = relabel_units(physical.plot_voltage_vs_distance())
    titles = [a.title.text for a in fig.select_yaxes() if a.title.text]
    assert any("kV" in t for t in titles) and not any("p.u." in t for t in titles)


def test_time_series_plots_use_clock_time():
    case = load_case(resolve_case_source("ieee123_bat", None), 12, 4, delta_t=0.5)
    result = run_case(case, "opf", "loss_min", "PQ", "lindist", "pyomo")
    fig = result.plot_system_timeseries()
    assert str(fig.data[0].x[0]) == "2000-01-01T06:00:00.000000000"
    assert "Time of day" in {a.title.text for a in fig.select_xaxes()}
    assert {a.tickformat for a in fig.select_xaxes() if a.visible is not False} == {
        "%H:%M"
    }
    bus_fig = result.plot_bus(10, t=13)
    assert "Time of day" in {a.title.text for a in bus_fig.select_xaxes()}


def test_schedule_info_reports_hours_of_data():
    from distopf.dashboard.layout import schedule_info

    case = load_case(resolve_case_source("ieee123_bat", None), 0, 4, delta_t=0.5)
    first_line = schedule_info(case)[0].children
    assert first_line.startswith(f"Schedule: {len(case.schedules) * 0.5:g} h of data")
    assert schedule_info(None)[0].children.startswith("Load a case")


def test_download_a_kept_run(two_ieee13_runs):
    import io
    import zipfile

    from distopf.dashboard.app import result_archive

    _, result, _ = two_ieee13_runs
    with zipfile.ZipFile(io.BytesIO(result_archive(result))) as archive:
        names = archive.namelist()
    assert "voltages.csv" in names and "solver_metrics.json" in names

    app = create_app(case=result.case, result=result)
    response = _post_callback(
        app.server.test_client(),
        "download.data",
        [_group("run-download", [1])],
        [],
        ['{"index":0,"type":"run-download"}.n_clicks'],
    )
    assert response["download"]["data"]["filename"].endswith(".zip")


def test_solver_log_collects_messages_and_tracebacks():
    from distopf.dashboard.solver_log import SolverLog

    log = SolverLog()
    log.add("first\nsecond line")
    try:
        raise ValueError("boom")
    except ValueError as exc:
        log.add_error("Run failed", exc)
    text = log.text()
    assert "first" in text and "second line" in text
    assert "Run failed" in text and "ValueError: boom" in text


def test_free_port_skips_a_port_in_use():
    import socket

    from distopf.dashboard.app import free_port

    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        busy = server.getsockname()[1]
        assert free_port("127.0.0.1", busy) != busy


def test_header_chip_uses_converged_and_optimal_labels(battery_case_and_result):
    from distopf.dashboard.layout import header_status

    case, opf_result = battery_case_and_result
    assert "OPF optimal" in header_status(case, opf_result)[0]
    pf_text = header_status(case, case.run_pf())[0]
    assert "converged" in pf_text and "optimal" not in pf_text
    text, css = header_status(case, None, run_failure="failed")
    assert "Solver log" in text and css == "chip bad"


def test_time_step_selects_the_plotted_step(battery_case_and_result):
    from distopf.report import report_tabs

    _, result = battery_case_and_result
    for name in ("Voltages", "Power Flows", "Generators"):
        for fig in report_tabs(result, t=1)[name]():
            assert len(fig.frames) == 0  # fixed step, no plotly animation slider


def test_exact_power_flow_view_keeps_the_batteries_tab(battery_case_and_result):
    from distopf.dashboard.app import DashboardState
    from distopf.report import report_tabs

    case, result = battery_case_and_result
    state = DashboardState(case=case, result=result, opf_result=result)
    state.show("fbs")
    assert state.result is not result
    assert "Batteries" in report_tabs(state.result)


def test_exact_power_flow_keeps_the_opf_result(battery_case_and_result):
    case, result = battery_case_and_result
    for solver in ("fbs", "opendss"):
        exact = case.run_pf(solver=solver, opf_result=result)
        assert exact.opf_result is result
        assert exact.solve_time != result.solve_time or exact.solver != result.solver
    assert case.run_pf().opf_result is None


def test_summary_shows_both_solves_for_an_exact_power_flow(battery_case_and_result):
    case, result = battery_case_and_result
    exact = case.run_pf(opf_result=result)
    captions = _texts(summary_content(case, exact), "Caption")
    assert captions[-3:-1] == ["OPF", "Exact power flow (FBS)"]
    # unit conversion keeps the link to the OPF
    from distopf.dashboard.units import to_physical_units

    assert to_physical_units(exact).opf_result is result


def test_saving_an_exact_power_flow_saves_the_opf_too(
    battery_case_and_result, tmp_path
):
    case, result = battery_case_and_result
    case.run_pf(opf_result=result).save(tmp_path)
    assert (tmp_path / "opf_result" / "solver_metrics.json").exists()
    assert (tmp_path / "solver_metrics.json").exists()


def test_control_rows_show_device_counts_and_grey_out_missing_devices():
    from distopf.dashboard.layout import control_rows

    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_bat")
    rows = control_rows(case)
    assert rows["bat"][0] == f"Batteries ({len(case.bat_data)})"
    assert not any(o["disabled"] for o in rows["gen"][2])
    no_bat = opf.create_case(opf.CASES_DIR / "csv" / "ieee13", ignore_bat=True)
    text, css, options = control_rows(no_bat)["bat"]
    assert text == "Batteries (0)" and "disabled" in css
    assert all(o["disabled"] for o in options)
    assert control_rows(None)["gen"][0] == "Generators"


def test_formulation_and_solver_dropdowns_use_proper_names():
    from distopf.dashboard.layout import (
        backend_options,
        formulation_options,
        solver_label,
    )

    labels = {o["value"]: o["label"] for o in formulation_options()}
    assert labels["lindist"] == "LinDistFlow"
    assert backend_options(["pyomo", "cvxpy"])[0]["label"] == "Pyomo"
    assert solver_label("ipopt") == "IPOPT"
    assert solver_label("unknown_solver") == "unknown_solver"


def test_capacitor_switching_changes_problem_type_and_switches_solver():
    client = create_app().server.test_client()

    def solver_callback(cap_control, solver):
        return _post_callback(
            client,
            "solver.options",
            ["pyomo", "lindist", "loss_min", cap_control, [], "opf"],
            [solver],
            ["cap-control.value"],
        )

    plain = solver_callback([], "ipopt")
    assert plain["solver-note"]["children"] == "Problem type: QP"
    assert plain["run-button"]["disabled"] is False

    mixed = solver_callback(["capacitors"], "ipopt")
    note = mixed["solver-note"]["children"]
    assert note.startswith("Problem type: MIQP. IPOPT cannot solve it; using ")
    assert mixed["solver"]["value"] != "ipopt"


def test_dashboard_offers_no_matrix_backends_or_formulations():
    from distopf.dashboard.layout import dashboard_formulations

    options = dashboard_formulations()
    assert set(options) == {"branchflow", "socp", "sdp", "lindist"}
    assert options["lindist"] == ["pyomo", "cvxpy"]
    assert all("matrix" not in w for ws in options.values() for w in ws)


def test_current_based_objectives_are_only_offered_for_branchflow_family():
    from distopf.dashboard.layout import objective_options

    def names(formulation):
        return {o["value"] for o in objective_options("pyomo", formulation)}

    assert "loss_i2r" not in names("lindist")
    assert "loss_i2r" not in {o["value"] for o in objective_options("pyomo")}
    for formulation in ("branchflow", "socp", "sdp"):
        assert "loss_i2r" in names(formulation)
    assert "loss_min" in names("lindist")


def test_system_timeseries_has_one_panel_per_metric(battery_case_and_result):
    from distopf.plot import _power_name

    _, result = battery_case_and_result
    fig = result.plot_system_timeseries()
    totals = result.system_totals()
    voltage_panels = 2  # max and min
    titled = [a.text for a in fig.layout.annotations if a.text]
    assert len(titled) == voltage_panels + len(totals.columns)
    for column in totals.columns:
        quantity, part = column.rsplit("_", 1)
        assert _power_name(quantity, part) in titled
    # A total's trace sits alone in its panel; only voltage panels hold several lines.
    by_axis = {}
    for trace in fig.data:
        by_axis.setdefault(trace.xaxis, []).append(trace.name)
    assert sorted(len(names) for names in by_axis.values())[:-2] == [1] * len(
        totals.columns
    )


def test_net_load_panels_total_or_per_phase(battery_case_and_result):
    _, result = battery_case_and_result
    total = result.plot_system_timeseries()
    names = {t.name for t in total.data}
    assert {"Net Active Load", "Net Reactive Load"} <= names
    assert not any(n.startswith("Slack") for n in names)

    per_phase = result.plot_system_timeseries(per_phase=True)
    phase_traces = [t for t in per_phase.data if t.name.startswith("Net Active Load ")]
    assert len(phase_traces) >= 3  # phases a, b, c
    summed = sum(t.y for t in phase_traces)
    expected = next(t for t in total.data if t.name == "Net Active Load").y
    assert summed == pytest.approx(expected)


def test_power_axes_name_active_and_reactive_separately(battery_case_and_result):
    from distopf.dashboard.units import relabel_units, to_physical_units

    _, result = battery_case_and_result
    fig = relabel_units(to_physical_units(result).plot_system_timeseries())
    titles = {a.title.text for a in fig.select_yaxes() if a.title.text}
    assert {"Active power (kW)", "Reactive power (kvar)", "Voltage (kV)"} <= titles
    assert not any("kW, kvar" in t for t in titles)


def test_bus_plot_axes_name_each_quantity_and_unit(battery_case_and_result):
    from distopf.dashboard.units import relabel_units, to_physical_units

    _, result = battery_case_and_result
    battery_bus = int(result.soc.id.iloc[0])
    fig = relabel_units(opf.plot_bus_timeseries(to_physical_units(result), battery_bus))
    axis_titles = {a.title.text for a in fig.select_yaxes() if a.title.text}
    assert {"Voltage (kV)", "Active power (kW)", "State of charge (%)"} <= axis_titles
    assert not any("kW, kvar" in t for t in axis_titles)
    # only the bottom panel carries the time-axis title
    x_titles = [a.title.text for a in fig.select_xaxes()]
    assert x_titles.count("Time of day") + x_titles.count("Time step") == 1


def test_bus_plot_splits_compared_runs_into_phase_columns(two_ieee13_runs):
    case, base, heavy = two_ieee13_runs
    bus = int(case.bus_data.id.iloc[3])
    fig = opf.plot_bus_timeseries({"base": base, "load 0.9": heavy}, bus)
    titles = [a.text for a in fig.layout.annotations if a.text]
    assert any("phase A" in title for title in titles)
    # each panel holds at most one line per run
    per_panel: dict = {}
    for trace in fig.data:
        per_panel.setdefault((trace.xaxis, trace.yaxis), []).append(trace.legendgroup)
    assert all(len(set(groups)) == len(groups) for groups in per_panel.values())


def test_battery_plot_titles_panels_and_axes(battery_case_and_result):
    _, result = battery_case_and_result
    fig = result.plot_batteries()
    assert {a.text for a in fig.layout.annotations} == {
        "Battery Active Power (discharging +)",
        "Battery SOC",
    }
    assert fig.layout.yaxis2.title.text == "Active power (p.u.)"
    assert fig.layout.yaxis.title.text == "State of charge (%)"


def test_every_power_panel_can_show_per_phase(battery_case_and_result):
    _, result = battery_case_and_result
    total = result.plot_system_timeseries()
    per_phase = result.plot_system_timeseries(per_phase=True)
    by_name = {t.name: t for t in total.data}
    for column, by_phase in result.system_totals_by_phase().items():
        quantity, part = column.rsplit("_", 1)
        from distopf.plot import _power_name

        name = _power_name(quantity, part)
        lines = [t for t in per_phase.data if t.name.startswith(f"{name} ")]
        assert lines, name  # one line per phase
        assert sum(line.y for line in lines) == pytest.approx(by_name[name].y)
    assert all(
        "Active Power" in t.name
        or "Reactive Power" in t.name
        or "Load" in t.name
        or len(t.name) <= 2
        for t in total.data
    )
    assert not any(t.name.endswith((" P", " Q")) for t in total.data)


def test_system_totals_by_phase_sum_to_totals(battery_case_and_result):
    _, result = battery_case_and_result
    totals = result.system_totals()
    by_phase = result.system_totals_by_phase()
    assert list(totals.columns) == list(by_phase)
    for column, frame in by_phase.items():
        assert frame.sum(axis=1).to_numpy() == pytest.approx(totals[column].to_numpy())


def test_active_and_reactive_panels_share_a_y_scale(battery_case_and_result):
    _, result = battery_case_and_result
    fig = result.plot_system_timeseries()
    axis_of = {trace.name: trace.yaxis for trace in fig.data}

    def layout_axis(trace_axis: str):
        return fig.layout["yaxis" + trace_axis[1:]]

    for left, right in (
        ("Net Active Load", "Net Reactive Load"),
        ("Load Active Power", "Load Reactive Power"),
        ("Generation Active Power", "Generation Reactive Power"),
    ):
        assert layout_axis(axis_of[right]).matches == axis_of[left]


def test_exact_fbs_keeps_capacitor_reactive_power(two_ieee13_runs):
    case, opf_result, _ = two_ieee13_runs
    assert len(case.cap_data) > 0
    exact = case.run_pf(opf_result=opf_result)
    cap_q = exact.capacitor_reactive_power
    assert cap_q is not None and set(cap_q["id"]) == set(case.cap_data["id"])
    assert "capacitor_q" in exact.system_totals()
    # Same units, sign and size as the OPF's capacitor power (voltages differ a bit).
    opf_q = opf_result.capacitor_reactive_power
    merged = cap_q.merge(opf_q, on=["id", "t"], suffixes=("_fbs", "_opf"))
    for phase in "abc":
        both = merged[[f"{phase}_fbs", f"{phase}_opf"]].dropna()
        assert len(both) > 0
        assert both[f"{phase}_fbs"].to_numpy() == pytest.approx(
            both[f"{phase}_opf"].to_numpy(), rel=0.1
        )
    # A plain power flow reports capacitor power too.
    assert case.run_pf().capacitor_reactive_power is not None


def test_cancelled_run_keeps_previous_result_and_reports_it(monkeypatch):
    app = create_app()
    client = app.server.test_client()
    _press(client, "run", _case_fields("ieee13"))

    def cancelled(job, cancel_event, log):
        raise RunCancelled("Run cancelled.")

    monkeypatch.setattr("distopf.dashboard.app.run_in_subprocess", cancelled)
    result_before = app.state.result
    response = _press(client, "run", _case_fields("ieee13"), version=1)

    assert response["status"]["children"] == "Run cancelled."
    assert response["version"]["data"] == 2
    assert app.state.result is result_before
    assert app.state.run_failure == ""
    assert "Run cancelled." in app.state.solver_log.text()
    assert not app.state.busy


def test_cancel_button_sets_the_cancel_flag():
    app = create_app()
    state = app.state
    response = _post_callback(
        app.server.test_client(),
        "status.children@",
        [1],
        [],
        ["cancel-button.n_clicks"],
        input_id="cancel-button",
    )
    assert response["status"]["children"] == "Cancelling ..."
    assert state.cancel_requested.is_set()


def test_run_while_another_is_in_progress_is_ignored():
    app = create_app()
    app.state.busy = True
    response = _press(app.server.test_client(), "run", _case_fields("ieee13"))
    assert response == {}
    assert app.state.case is None


def _tap_frame(values_by_t):
    """reg_taps-style frame: one regulator on phases a and c, one on phase b."""
    rows = []
    for t, (a, b, c) in enumerate(values_by_t):
        rows.append(
            dict(fb=1, tb=2, from_name="150", to_name="150r", t=t, a=a, b=None, c=c)
        )
        rows.append(
            dict(fb=3, tb=4, from_name="9", to_name="9r", t=t, a=None, b=b, c=None)
        )
    return pd.DataFrame(rows)


def test_regulator_tap_heatmap_has_a_row_per_regulator_phase():
    taps = _tap_frame([(2, -3, 0), (1, 4, -1)])
    ratios = taps.assign(
        a=1 + 0.00625 * taps.a, b=1 + 0.00625 * taps.b, c=1 + 0.00625 * taps.c
    )
    fig = plot_regulator_taps(taps, ratios, delta_t=1)

    heat = fig.data[0]
    assert list(heat.y) == ["150→150r · a", "150→150r · c", "9→9r · b"]
    assert list(heat.x) == ["00:00", "01:00"]
    assert heat.z.tolist() == [[2, 1], [0, -1], [-3, 4]]
    assert heat.customdata[0][0] == pytest.approx(1.0125)
    assert (heat.zmin, heat.zmax) == (-4, 4)  # colour scale centred on zero


def test_regulator_tab_appears_only_with_tap_results(battery_case_and_result):
    _, result = battery_case_and_result
    assert "Regulators" not in report_tabs(result)

    with_taps = replace(result, reg_taps=_tap_frame([(2, -3, 0)]))
    assert "Regulators" in report_tabs(with_taps)
    assert len(report_tabs(with_taps)["Regulators"]()) == 1


def _case_tap_frame(case, tap, n_steps):
    """reg_taps-style frame with ``tap`` on every phase of each of the case's regulators."""
    rows = [
        dict(
            fb=reg.fb,
            tb=reg.tb,
            from_name=str(reg.fb),
            to_name=str(reg.tb),
            t=step,
            **{ph: float(tap) if ph in reg.phases else None for ph in "abc"},
        )
        for step in range(n_steps)
        for reg in case.reg_data.itertuples()
    ]
    return pd.DataFrame(rows)


def test_exact_power_flow_keeps_the_opf_regulator_decisions(battery_case_and_result):
    case, result = battery_case_and_result
    taps = _case_tap_frame(case, 2, n_steps=3)
    state = DashboardState(case=case, result=result)
    state.opf_result = replace(result, reg_taps=taps)

    state.show("fbs")

    assert state.result.reg_taps is taps
    assert "Regulators" in report_tabs(state.result)


def test_network_shows_regulator_icons_between_separated_buses():
    case = load_case(resolve_case_source("ieee123", None))
    fig = network_figure(case, None)
    icons = next(trace for trace in fig.data if trace.name == "Regulators")
    xy = bus_positions(fig)

    assert len(icons.x) == len(case.reg_data)
    for icon_x, icon_y, reg in zip(icons.x, icons.y, case.reg_data.itertuples()):
        (x1, y1), (x2, y2) = xy[reg.fb], xy[reg.tb]
        assert ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 >= REGULATOR_GAP * 0.99
        assert (icon_x, icon_y) == pytest.approx(((x1 + x2) / 2, (y1 + y2) / 2))


def test_regulator_hover_shows_case_taps_then_the_result_taps(battery_case_and_result):
    case, result = battery_case_and_result
    first = case.reg_data.iloc[0]
    phase = first.phases[0]

    def first_hover(shown):
        fig = network_figure(case, shown)
        return next(t for t in fig.data if t.name == "Regulators").text[0]

    assert "Tap positions (case)" not in first_hover(
        replace(result, reg_taps=_case_tap_frame(case, 5, 3))
    )
    assert f"Phase {phase}: +5" in first_hover(
        replace(result, reg_taps=_case_tap_frame(case, 5, 3))
    )
    assert "Tap positions (case)" in first_hover(result)


def _separated(positions, branches, regulator):
    """Positions after ``_separate_regulator_buses``; buses are numbered from 1."""
    buses = pd.DataFrame(
        [dict(id=i + 1, x=x, y=y) for i, (x, y) in enumerate(positions)]
    )
    moved = buses.copy()
    _separate_regulator_buses(
        moved,
        pd.DataFrame(branches, columns=["fb", "tb"]),
        pd.DataFrame([regulator], columns=["fb", "tb"]),
    )
    return moved.set_index("id")[["x", "y"]]


def _shift(before, after, bus):
    """Unit direction a bus moved in (and how far)."""
    moved = after.loc[bus].to_numpy() - before[bus - 1]
    distance = float(np.hypot(*moved))
    return moved / distance, distance


def test_regulator_buses_separate_along_the_line_that_continues_downstream():
    # 1 -> 2 (regulator, same point) -> 3 -> 4; the feeder runs up and to the left.
    positions = [(0, 0), (0, 0), (-0.3, 0.3), (-0.6, 0.6)]
    after = _separated(positions, [(1, 2), (2, 3), (3, 4)], (1, 2))

    direction, distance = _shift(positions, after, 2)
    assert direction == pytest.approx([-(2**-0.5), 2**-0.5])
    assert distance == pytest.approx(REGULATOR_GAP)
    assert after.loc[1].tolist() == [0, 0]  # the source side stays put
    assert after.loc[3].tolist() == [-0.3, 0.3]  # buses further away do not move
    assert after.loc[4].tolist() == [-0.6, 0.6]


def test_regulator_separation_looks_past_other_co_located_buses():
    # 2 and 3 sit on the source bus too; the feeder turns downward at bus 4.
    positions = [(0, 0), (0, 0), (0, 0), (0, -0.5)]
    after = _separated(positions, [(1, 2), (2, 3), (3, 4)], (1, 2))
    assert _shift(positions, after, 2)[0] == pytest.approx([0, -1])


def test_regulator_at_the_end_of_a_feeder_continues_the_way_it_arrived():
    # Nothing downstream is apart from the regulator; the feeder came from above.
    positions = [(0, 1), (0, 0), (0, 0)]
    after = _separated(positions, [(1, 2), (2, 3)], (2, 3))
    assert _shift(positions, after, 3)[0] == pytest.approx([0, -1])


def test_isolated_regulator_moves_away_from_the_surrounding_buses():
    # Branch 3->4 is the regulator; other buses are all to the left of it.
    positions = [(-1, 0), (-1, 0.2), (0, 0), (0, 0)]
    after = _separated(positions, [(1, 2), (3, 4)], (3, 4))
    assert _shift(positions, after, 4)[0][0] > 0.9


def test_regulator_separation_pushes_only_the_buses_it_would_crowd():
    # Bus 3 is closer than the gap and bus 4 sits just beyond it: both must give
    # way; bus 5 is far enough along that it stays.
    positions = [(0, 0), (0, 0), (0.03, 0), (0.12, 0), (0.6, 0)]
    after = _separated(positions, [(1, 2), (2, 3), (3, 4), (4, 5)], (1, 2))

    assert after.loc[2].tolist() == pytest.approx([REGULATOR_GAP, 0])
    for near, far in ((2, 3), (3, 4)):
        gap = after.loc[far].to_numpy() - after.loc[near].to_numpy()
        assert gap[0] >= MIN_BUS_SPACING - 1e-9 and gap[1] == pytest.approx(0)
    assert after.loc[5].tolist() == [0.6, 0]


def test_regulator_separation_moves_buses_drawn_at_the_same_point_together():
    positions = [(0, 0), (0, 0), (0, 0), (0.5, 0)]
    after = _separated(positions, [(1, 2), (2, 3), (3, 4)], (1, 2))
    assert after.loc[2].tolist() == after.loc[3].tolist()
    assert after.loc[4].tolist() == [0.5, 0]


def _group(kind, values, prop="n_clicks"):
    """A wildcard (ALL) input as Dash sends it: one item per chip, ids 0, 1, ..."""
    return [
        {"id": {"index": i, "type": kind}, "property": prop, "value": value}
        for i, value in enumerate(values)
    ]


def _state_with_runs(two_ieee13_runs, n_runs=2):
    """A state holding ``n_runs`` kept runs; the last one is active."""
    case, base, lighter = two_ieee13_runs
    state = create_app(case=case, result=base).state
    for n in range(1, n_runs):
        state.result = state.opf_result = lighter if n % 2 else base
        state.exact_results = {}
        state.add_run()
    return state


def test_runs_are_kept_automatically_with_unique_labels(two_ieee13_runs):
    state = _state_with_runs(two_ieee13_runs, n_runs=3)
    labels = [run.label for run in state.runs]
    assert len(set(labels)) == 3 and labels[1].endswith("(2)")
    assert state.active_id == state.runs[-1].run_id


def test_oldest_other_run_is_dropped_beyond_the_limit(two_ieee13_runs):
    from distopf.dashboard.compare import MAX_RUNS

    state = _state_with_runs(two_ieee13_runs, n_runs=MAX_RUNS)
    first, second = state.runs[0], state.runs[1]
    state.result = state.opf_result = first.result
    dropped = state.add_run()

    assert dropped == first.label
    assert len(state.runs) == MAX_RUNS
    assert state.runs[0] is second and state.get_run(state.active_id) is state.runs[-1]


def test_showing_another_run_swaps_the_shown_result(two_ieee13_runs):
    state = _state_with_runs(two_ieee13_runs, n_runs=2)
    first, second = state.runs
    assert state.result is second.result

    state.activate(first.run_id)

    assert state.result is first.result and state.opf_result is first.opf_result
    assert state.active_id == first.run_id
    assert list(state.runs_to_compare()) == [
        state.run_display_label(first)
    ]  # none auto-compared


def test_compared_runs_follow_the_active_run_and_leave_when_shown(two_ieee13_runs):
    state = _state_with_runs(two_ieee13_runs, n_runs=3)
    a, b, c = state.runs
    state.set_compared(a.run_id, True)
    state.set_compared(c.run_id, True)  # c is active: cannot be compared with itself
    label = state.run_display_label
    assert list(state.runs_to_compare()) == [label(c), label(a)]
    assert state.baseline == label(c)

    state.choose_baseline(label(a))
    assert state.baseline == label(a)
    state.set_compared(a.run_id, False)
    assert state.baseline == label(c)  # the baseline left the comparison

    state.set_compared(b.run_id, True)
    state.activate(b.run_id)
    assert state.compared_ids == []


def test_exact_view_changes_the_active_runs_label_and_stays_with_it(two_ieee13_runs):
    state = _state_with_runs(two_ieee13_runs, n_runs=2)
    first, second = state.runs
    state.show("fbs")
    assert second.view == "fbs" and second.result is state.result
    assert list(state.runs_to_compare()) == [state.run_display_label(second)]
    assert state.run_full_label(second) == f"{second.label} · exact FBS"

    state.activate(first.run_id)
    state.activate(second.run_id)
    assert state.view == "fbs" and state.result is second.result


def test_closing_runs_clears_what_they_were_showing(two_ieee13_runs):
    state = _state_with_runs(two_ieee13_runs, n_runs=3)
    a, b, c = state.runs
    state.set_compared(a.run_id, True)
    state.choose_baseline(state.run_display_label(a))

    state.close_run(a.run_id)
    assert state.compared_ids == [] and state.baseline == state.run_display_label(c)

    state.close_run(c.run_id)  # the shown run
    assert state.result is None and state.active_id is None
    assert [run.run_id for run in state.runs] == [b.run_id]


def test_loading_a_case_keeps_the_runs_but_shows_none(two_ieee13_runs):
    state = _state_with_runs(two_ieee13_runs, n_runs=2)
    state.clear_results()
    assert len(state.runs) == 2 and state.result is None and state.active_id is None


def test_run_buttons_show_compare_and_close_runs_through_callbacks(two_ieee13_runs):
    app = create_app(case=two_ieee13_runs[0], result=two_ieee13_runs[1])
    state = app.state
    state.result = state.opf_result = two_ieee13_runs[2]
    state.add_run()
    first, second = state.runs
    client = app.server.test_client()

    def press(kind, prop, values, changed):
        return _post_callback(
            client,
            "version.data@",
            [_group(kind, values, prop)],
            [5],
            [f'{{"index":{changed},"type":"{kind}"}}.{prop}'],
            input_id=kind,
        )

    # Re-rendered chips report n_clicks=None: not a click.
    assert press("run-select", "n_clicks", [None, None], 0) == {}
    assert state.active_id == second.run_id

    assert press("run-select", "n_clicks", [1, None], 0)["version"]["data"] == 6
    assert state.active_id == first.run_id

    # Only the non-shown chip has a checkbox; ticking it compares that run.
    group = [
        {
            "id": {"index": 1, "type": "run-compare"},
            "property": "value",
            "value": ["compare"],
        }
    ]
    response = _post_callback(
        client,
        "version.data@",
        [group],
        [5],
        ['{"index":1,"type":"run-compare"}.value'],
        input_id="run-compare",
    )
    assert response["version"]["data"] == 6 and state.compared_ids == [second.run_id]
    # The same state again changes nothing.
    again = _post_callback(
        client,
        "version.data@",
        [group],
        [6],
        ['{"index":1,"type":"run-compare"}.value'],
        input_id="run-compare",
    )
    assert again == {}

    press("run-close", "n_clicks", [None, 1], 1)
    assert [run.run_id for run in state.runs] == [first.run_id]


def test_run_chips_mark_the_shown_run_and_offer_compare_on_the_others(
    two_ieee13_runs,
):
    from distopf.dashboard.layout import run_chips

    state = _state_with_runs(two_ieee13_runs, n_runs=3)
    a, b, c = state.runs
    state.set_compared(a.run_id, True)

    strip = run_chips(
        state.runs, state.active_id, state.compared_ids, state.run_display_label
    )
    heading, *chips = strip

    assert "up to 5" in heading.children
    assert [chip.className for chip in chips] == [
        "run-chip compared",
        "run-chip",
        "run-chip shown",
    ]
    checkboxes = {
        chip.children[1].id["index"]: chip.children[1].value
        for chip in chips
        if chip.children[1].id["type"] == "run-compare"
    }
    assert checkboxes == {a.run_id: ["compare"], b.run_id: []}  # none on the shown run
    assert run_chips([], None, [], state.run_display_label) == []


def test_each_run_press_keeps_a_run_and_the_new_one_is_shown():
    app = create_app()
    client = app.server.test_client()
    first = _press(client, "run", _case_fields("ieee13"))
    _press(client, "run", _case_fields("ieee13"), version=first["version"]["data"])

    state = app.state
    assert len(state.runs) == 2
    assert state.active_id == state.runs[-1].run_id
    assert state.result is state.runs[-1].result
    assert state.runs[0].label != state.runs[1].label


def test_long_run_names_become_run_numbers_in_legends(two_ieee13_runs):
    state = _state_with_runs(two_ieee13_runs, n_runs=2)
    first, second = state.runs
    state.set_compared(first.run_id, True)
    first.label = "ieee13 · lindist/pyomo · loss_min · ipopt"
    second.label = "ieee13 · lindist/pyomo · loss_min · ipopt (2)"

    assert list(state.runs_to_compare()) == ["Run 2", "Run 1"]
    assert state.abbreviations() == {
        "Run 2": second.label,
        "Run 1": first.label,
    }
    first.label = "base"  # a short, user-friendly name is kept as is
    assert list(state.runs_to_compare()) == ["Run 2", "base"]
    assert state.abbreviations() == {"Run 2": second.label}

    state.show("fbs")
    assert state.run_display_label(second) == "Run 2 · exact FBS"
    assert state.run_full_label(second) == f"{second.label} · exact FBS"


def test_both_views_compare_the_opf_with_its_exact_power_flow(two_ieee13_runs):
    state = _state_with_runs(two_ieee13_runs, n_runs=2)
    state.runs[-1].label = "base"
    state.compare_views = True
    assert len(state.runs_to_compare()) == 1  # no exact power flow yet

    state.show("fbs")
    names = list(state.runs_to_compare())

    assert names == ["base · exact FBS", "base · OPF"]
    results = list(state.runs_to_compare().values())
    assert results[0] is state.result and results[1] is state.opf_result
    assert state.baseline == names[1]  # differences are exact minus OPF
    state.choose_baseline(names[0])
    assert state.baseline == names[0]

    state.compare_views = False
    assert list(state.runs_to_compare().values()) == [state.result]


def test_both_views_toggle_drives_the_checkbox_and_the_comparison(two_ieee13_runs):
    app = create_app(case=two_ieee13_runs[0], result=two_ieee13_runs[1])
    client = app.server.test_client()

    response = _post_callback(
        client, "version.data@", ["both"], [4], ["result-view.value"], "result-view"
    )
    assert response["version"]["data"] == 5 and app.state.compare_views
    # The checkbox follows (an exact power flow is needed for the comparison).
    checkbox = _post_callback(
        client, "show-exact.value", ["both"], [[]], ["result-view.value"]
    )
    assert checkbox["show-exact"]["value"] == ["exact"]
    # Checking the box while "Both" is shown keeps "Both".
    kept = _post_callback(
        client, "result-view.value", [["exact"]], ["both"], ["show-exact.value"]
    )
    assert kept == {}


def test_run_name_labels_the_run_and_is_cleared_after_a_run():
    app = create_app()
    client = app.server.test_client()
    first = _press(client, "run", _case_fields("ieee13"), run_name="  Base  ")
    assert first["run-name"]["value"] == ""
    second = _press(
        client,
        "run",
        _case_fields("ieee13"),
        version=first["version"]["data"],
        run_name="Base",
    )
    assert second["run-name"]["value"] == ""
    assert [run.label for run in app.state.runs] == ["Base", "Base (2)"]


def test_a_name_typed_before_load_is_kept():
    app = create_app()
    response = _press(
        app.server.test_client(), "load", _case_fields("ieee13"), run_name="Base"
    )
    assert "run-name" not in response  # no update: the name waits for a run


def test_replace_shown_run_swaps_it_and_keeps_its_name_unless_renamed():
    app = create_app()
    client = app.server.test_client()
    first = _press(client, "run", _case_fields("ieee13"), run_name="Base")
    version = first["version"]["data"]

    again = _press(
        client, "run", _case_fields("ieee13"), version=version, replace=["replace"]
    )
    state = app.state
    assert [run.label for run in state.runs] == ["Base"]  # swapped, name kept
    assert (
        state.active_id == state.runs[0].run_id and state.result is state.runs[0].result
    )

    _press(
        client,
        "run",
        _case_fields("ieee13"),
        version=again["version"]["data"],
        run_name="Renamed",
        replace=["replace"],
    )
    assert [run.label for run in state.runs] == ["Renamed"]


def test_replace_with_nothing_shown_just_adds_a_run():
    app = create_app()
    _press(app.server.test_client(), "run", _case_fields("ieee13"), replace=["replace"])
    assert len(app.state.runs) == 1


def test_run_chips_show_the_objective_or_the_losses(two_ieee13_runs):
    from distopf.dashboard.app import _run_note
    from distopf.dashboard.layout import run_chips

    state = _state_with_runs(two_ieee13_runs, n_runs=2)
    assert _run_note(state.result).startswith("obj ")
    power_flow = run_case(state.case, "pf")
    note = _run_note(power_flow)  # no objective: show the losses instead
    assert note.endswith(" % loss") and float(note.split()[0]) > 0

    _, first, _ = run_chips(
        state.runs,
        state.active_id,
        state.compared_ids,
        state.run_full_label,
        lambda run: _run_note(run.result),
    )
    metric = first.children[0].children[-1]
    assert metric.className == "run-metric"
    assert metric.children == _run_note(state.runs[0].result)
