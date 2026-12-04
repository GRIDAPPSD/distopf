"""Dash dashboard: actions, figures, and callback wiring."""

import pytest

pytest.importorskip("dash")

import distopf as opf  # noqa: E402
from distopf.api import formulation_wrappers  # noqa: E402
from distopf.dashboard import create_app  # noqa: E402
from distopf.dashboard.app import (  # noqa: E402
    load_case,
    override_note,
    resolve_case_source,
    run_case,
)
from distopf.dashboard.figures import (  # noqa: E402
    SELECTION_TRACE_INDEX,
    bus_detail_figure,
    bus_positions,
    network_figure,
)
from distopf.dashboard.layout import summary_tables  # noqa: E402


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
    ring = fig.data[SELECTION_TRACE_INDEX]
    assert ring.name == "Selected bus"
    assert tuple(ring.x) == (0.1,) and tuple(ring.y) == (0.2,)
    assert set(bus_positions(fig)) == set(case.bus_data.id)


def test_bus_detail_rows_follow_devices_at_bus(battery_case_and_result):
    case, result = battery_case_and_result
    battery_bus = int(result.soc.id.iloc[0])
    titles = [a.text for a in bus_detail_figure(result, battery_bus).layout.annotations]
    assert titles[0] == "Voltage (p.u.)"
    assert "Battery SOC (%)" in titles

    swing = int(case.bus_data.loc[case.bus_data.bus_type == "SWING", "id"].iloc[0])
    swing_titles = [a.text for a in bus_detail_figure(result, swing).layout.annotations]
    assert swing_titles == ["Voltage (p.u.)"]


def test_summary_tables_before_and_after_run(battery_case_and_result):
    case, result = battery_case_and_result
    assert [t.children[0].children for t in summary_tables(case, None)] == ["Case"]
    captions = [t.children[0].children for t in summary_tables(case, result)]
    assert captions == ["Run", "System totals (s_base = 1,000 kVA)"]


LOAD_OR_RUN = "..version.data...status.children...case-dirty.data"


def _post_callback(client, output_prefix, inputs, state, changed):
    """Call one Dash callback through its HTTP endpoint, as the browser would."""
    dependencies = client.get("/_dash-dependencies").get_json()
    dep = next(d for d in dependencies if output_prefix in d["output"])
    outputs = []
    for item in dep["output"].strip(".").split("..."):
        component_id, prop = item.split(".", 1)
        outputs.append({"id": component_id, "property": prop.split("@")[0]})
    is_multi_output = dep["output"].startswith("..")

    def values(specs, given):
        return [
            {"id": spec["id"], "property": spec["property"], "value": value}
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


def _press(client, button, case_fields, case_dirty=False, version=0, view="opf"):
    """Press Load or Run with the given case form fields and default run options."""
    # analysis, objective, control, formulation, wrapper, mi-controls,
    # solver, pf-solver, result-view, target
    run_options = [
        *["opf", "loss_min", "PQ", "lindist", "pyomo", [], "", "fbs", view, None]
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
    # builtin, path, start, n_steps, load_mult, gen_mult, v_min, v_max,
    # v_swing, cvr_p, cvr_q, disable
    return [name, path, 0, n_steps, None, None, None, None, None, None, None, []]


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
    assert app.state.result.case is case


def test_failed_load_reports_error_instead_of_raising():
    app = create_app()
    client = app.server.test_client()
    response = _press(client, "load", _case_fields("ieee13", path="does/not/exist"))

    status = response["status"]["children"]["props"]
    assert status["className"] == "error"
    assert status["children"].startswith("Error:")
    assert app.state.case is None


def test_summary_tab_renders_when_several_inputs_change_at_once():
    # On page load Dash sends one call with the tab, time step and version all
    # changed; the selection-only shortcut must not swallow it.
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    client = create_app(case=case).server.test_client()
    response = _post_callback(
        client,
        "tab-content.children",
        ["Summary", None, 0, 1],
        ["opf"],
        ["time-step.value", "result-tabs.value", "version.data"],
    )
    content = response["tab-content"]["children"]["props"]["children"]
    tables = content[-1]["props"]["children"]  # after an optional banner
    caption = tables[0]["props"]["children"][0]
    assert caption["type"] == "Caption"
    assert caption["props"]["children"] == "Case"


def test_bus_change_does_not_rebuild_other_tabs(battery_case_and_result):
    case, result = battery_case_and_result
    client = create_app(case=case, result=result).server.test_client()
    response = _post_callback(
        client,
        "tab-content.children",
        ["Power Flows", 12, 0, 1],
        ["opf"],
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
    assert options[0] == {"label": "Default (ipopt)", "value": ""}
    assert all(o["value"] for o in options[1:])


def test_solver_options_grey_out_unsupported_solvers():
    from distopf.dashboard.layout import solver_options

    milp = solver_options("pyomo", "MILP")
    assert milp[0]["disabled"] is True  # default ipopt cannot do MILP
    assert milp[0]["label"] == "Default (ipopt) (no MILP)"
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


def test_pinning_is_capped_and_labels_are_unique(two_ieee13_runs):
    from distopf.dashboard.compare import MAX_PINNED

    case, result, _ = two_ieee13_runs
    app = create_app(case=case, result=result)
    state = app.state
    for _ in range(MAX_PINNED + 1):
        state.pin_current("base")
    assert [p.label for p in state.pinned] == ["base", "base (2)", "base (3)"]
    state.unpin(state.pinned[1].pin_id)
    assert [p.label for p in state.pinned] == ["base", "base (3)"]


def test_pin_and_unpin_through_callbacks(two_ieee13_runs):
    case, result, _ = two_ieee13_runs
    app = create_app(case=case, result=result)
    client = app.server.test_client()
    prefix = "pin-label.value"
    _post_callback(client, prefix, [1, []], ["my run", 1], ["pin-button.n_clicks"])
    assert [p.label for p in app.state.pinned] == ["my run"]

    pin_id = app.state.pinned[0].pin_id
    button = '{"index":' + str(pin_id) + ',"type":"unpin"}.n_clicks'
    # A freshly rendered remove button reports n_clicks=None: not a click.
    response = _post_callback(client, prefix, [1, [None]], ["", 2], [button])
    assert len(app.state.pinned) == 1 and response == {}


def test_comparison_table_lists_runs_and_differences(two_ieee13_runs):
    from distopf.dashboard.compare import comparison_table, voltage_difference

    case, base, lighter = two_ieee13_runs
    header, rows = comparison_table({"Current": base, "load 0.9": lighter})
    assert header == ["Metric", "Current (baseline)", "load 0.9"]
    by_name = {row[0]: row[1:] for row in rows}

    max_dv, mean_dv = voltage_difference(base, lighter)
    assert by_name["Max |ΔV| vs baseline (p.u.)"] == ["–", f"{max_dv:.5f}"]
    assert by_name["Mean |ΔV| vs baseline (p.u.)"] == ["–", f"{mean_dv:.5f}"]
    assert 0 < mean_dv <= max_dv

    # Less load means less power from the substation.
    slack_change = by_name["Slack P Δ vs baseline (kW)"][1]
    slack_percent = by_name["Slack P Δ vs baseline (%)"][1]
    assert slack_change.startswith("-") and slack_percent.endswith("%")
    base_p = base.system_totals().slack_p.mean()
    expected = 100 * (lighter.system_totals().slack_p.mean() - base_p) / base_p
    assert slack_percent == f"{expected:+.2f}%"


def test_comparison_skips_runs_on_other_networks(two_ieee13_runs):
    from distopf.dashboard.compare import comparison_table, split_by_network
    from distopf.dashboard.layout import comparison_summary

    case, base, _ = two_ieee13_runs
    other = run_case(load_case(resolve_case_source("ieee34", None)), "pf")
    runs = {"Current": base, "ieee34": other}
    assert split_by_network(case, runs) == ({"Current": base}, ["ieee34"])
    _, rows = comparison_table(runs)
    assert {row[0]: row[2] for row in rows}["Max |ΔV| vs baseline (p.u.)"] == "–"
    warnings = [
        c
        for c in comparison_summary(case, "ieee13", runs, "Current")
        if getattr(c, "className", "") == "note warning"
    ]
    assert "ieee34" in warnings[0].children


def test_comparison_tab_figures_overlay_runs(two_ieee13_runs):
    from distopf.dashboard.compare import comparison_tab_figures

    case, base, lighter = two_ieee13_runs
    runs = {"Current": base, "load 0.9": lighter}
    voltages = comparison_tab_figures("Voltages", case, runs, None)
    assert [f.layout.title.text for f in voltages] == [
        "Voltage vs distance",
        "Voltage difference from Current",
    ]
    assert {tr.name for tr in voltages[0].data} == {"Current", "load 0.9"}
    flows = comparison_tab_figures("Power Flows", case, runs, None)
    assert flows[-1].layout.title.text == "Current: power flow by branch"
    timeseries = comparison_tab_figures("Timeseries", case, runs, None)
    assert {tr.name for tr in timeseries[0].data} == {"Current", "load 0.9"}


def test_bus_detail_overlays_runs(two_ieee13_runs):
    case, base, lighter = two_ieee13_runs
    bus = int(case.bus_data.id.iloc[3])
    single = bus_detail_figure(base, bus)
    compared = bus_detail_figure({"Current": base, "load 0.9": lighter}, bus)
    assert len(compared.data) == 2 * len(single.data)
    groups = {tr.legendgroup for tr in compared.data}
    assert groups == {"Current", "load 0.9"}
    assert compared.layout.title.text.endswith("runs compared")


def test_target_objective_runs_with_target_text():
    case = load_case(resolve_case_source("ieee13", None))
    result = run_case(
        case, "opf", "target_p_total", "", "lindist", "matrix", target="3.0"
    )
    assert result.converged
    with pytest.raises(ValueError, match="needs a target"):
        run_case(case, "opf", "target_p_total", "", "lindist", "matrix", target="")


def test_baseline_can_be_a_pinned_run(two_ieee13_runs):
    from distopf.dashboard.compare import comparison_table, comparison_tab_figures

    case, base, lighter = two_ieee13_runs
    runs = {"Current": base, "load 0.9": lighter}
    header, rows = comparison_table(runs, baseline="load 0.9")
    assert header == ["Metric", "Current", "load 0.9 (baseline)"]
    slack = {row[0]: row[1:] for row in rows}["Slack P Δ vs baseline (kW)"]
    assert slack[0].startswith("+") and slack[1] == "–"  # Current has more load
    voltages = comparison_tab_figures("Voltages", case, runs, None, "load 0.9")
    assert voltages[1].layout.title.text == "Voltage difference from load 0.9"


def test_unpinning_the_baseline_falls_back_to_current(two_ieee13_runs):
    case, base, lighter = two_ieee13_runs
    state = create_app(case=case, result=base).state
    state.result = lighter
    state.pin_current("lighter")
    state.result = base
    state.baseline = "lighter"
    state.unpin(state.pinned[0].pin_id)
    assert state.baseline == "Current"


def test_network_run_picker_appears_only_while_comparing(two_ieee13_runs):
    from distopf.dashboard.app import _network_run_choice

    case, base, lighter = two_ieee13_runs
    state = create_app(case=case, result=base).state
    assert _network_run_choice(state, None) == (
        ["Current"],
        "Current",
        {"display": "none"},
    )
    state.result = lighter
    state.pin_current("lighter")
    state.result = base
    assert _network_run_choice(state, "lighter") == (
        ["Current", "lighter"],
        "lighter",
        {},
    )
    assert _network_run_choice(state, "gone")[1] == "Current"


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
