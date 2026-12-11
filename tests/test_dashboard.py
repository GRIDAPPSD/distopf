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
    bus_positions,
    network_figure,
)
from distopf.dashboard.layout import summary_tables  # noqa: E402
from distopf.report import summary_rows  # noqa: E402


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
    titles = [
        a.text for a in opf.plot_bus_timeseries(result, battery_bus).layout.annotations
    ]
    assert titles[0] == "Voltage (p.u.)"
    assert "Battery SOC (%)" in titles

    swing = int(case.bus_data.loc[case.bus_data.bus_type == "SWING", "id"].iloc[0])
    swing_titles = [
        a.text for a in opf.plot_bus_timeseries(result, swing).layout.annotations
    ]
    assert swing_titles == ["Voltage (p.u.)"]


def test_summary_tables_before_and_after_run(battery_case_and_result):
    case, result = battery_case_and_result
    assert [t.children[0].children for t in summary_tables(case, None)] == ["Case"]
    captions = [
        t.children[0].children for t in summary_tables(case, result, "physical")
    ]
    assert captions == ["Run", "System totals (s_base = 1,000 kVA)"]
    captions = [t.children[0].children for t in summary_tables(case, result, "pu")]
    assert captions == ["Run", "System totals (p.u.)"]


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
    # analysis, objective, gen-control, bat-control, formulation, wrapper,
    # mi-controls, solver, pf-solver, show-exact, exact-method, target
    show_exact = [] if view == "opf" else ["exact"]
    run_options = [
        *["opf", "loss_min", ["P", "Q"], ["P"], "lindist", "pyomo", [], "", "fbs"],
        *[show_exact, "fbs" if view == "opf" else view, None],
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

    status = response["status"]["children"]["props"]
    assert status["className"] == "error"
    assert status["children"].startswith("Path does not exist")  # short, no traceback
    assert app.state.case is None


def test_summary_tab_renders_when_several_inputs_change_at_once():
    # On page load Dash sends one call with the tab, time step and version all
    # changed; the selection-only shortcut must not swallow it.
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    client = create_app(case=case).server.test_client()
    response = _post_callback(
        client,
        "tab-content.children",
        ["Summary", None, 0, 1, "pu"],
        [[], "fbs"],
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
        ["Power Flows", 12, 0, 1, "pu"],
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
    assert rows["Status"] == "–"
    assert rows["Step range"] == "12 to 15"
    assert "Time steps" not in rows
    opf_rows = dict(summary_rows(run_case(case, "opf", "loss_min", "", "lindist")))
    assert opf_rows["Status"] not in ("–", "")


def test_short_error_hides_details():
    from distopf.dashboard.app import short_error

    assert short_error(
        ValueError("Problem is INFEASIBLE" + chr(10) + "long solver log")
    ) == ("Infeasible")
    assert short_error(ValueError("bad thing" + chr(10) + "traceback")) == "bad thing"
    assert len(short_error(ValueError("x" * 500))) <= 70


def test_failed_run_shows_only_a_short_note():
    app = create_app()
    client = app.server.test_client()
    fields = _case_fields("ieee13")
    fields[5] = 100  # load multiplier far beyond what the network can serve
    status = _press(client, "run", fields)["status"]["children"]["props"]
    assert status["className"] == "error"
    assert len(status["children"]) <= 70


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
    assert fig.layout.xaxis2.title.text == "Time of day"
    assert fig.layout.xaxis2.tickformat == "%H:%M"
    bus_fig = result.plot_bus(10, t=13)
    assert "Time of day" in {a.title.text for a in bus_fig.select_xaxes()}


def test_schedule_info_reports_hours_of_data():
    from distopf.dashboard.layout import schedule_info

    case = load_case(resolve_case_source("ieee123_bat", None), 0, 4, delta_t=0.5)
    first_line = schedule_info(case)[0].children
    assert first_line.startswith(f"Schedule: {len(case.schedules) * 0.5:g} h of data")
    assert schedule_info(None)[0].children.startswith("Load a case")


def test_download_current_and_pinned_results(two_ieee13_runs):
    import io
    import zipfile

    from distopf.dashboard.app import result_archive

    _, result, _ = two_ieee13_runs
    with zipfile.ZipFile(io.BytesIO(result_archive(result))) as archive:
        names = archive.namelist()
    assert "voltages.csv" in names and "solver_metrics.json" in names

    app = create_app(case=result.case, result=result)
    client = app.server.test_client()
    response = _post_callback(
        client,
        "download.data",
        [1, []],
        [],
        ["download-current.n_clicks"],
    )
    assert response["download"]["data"]["filename"].endswith(".zip")
