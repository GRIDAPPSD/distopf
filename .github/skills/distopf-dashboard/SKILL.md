---
name: distopf-dashboard
description: 'Build, extend, test or debug the DistOPF interactive Dash dashboard (src/distopf/dashboard, `distopf dashboard`, `result.dashboard()`). Use when: adding a sidebar control, objective, formulation/backend/solver option, result tab, network option, summary table, units conversion or comparison feature to the DistOPF dashboard; changing its layout or CSS; fixing a dashboard callback; writing or updating tests/test_dashboard.py; launching or screenshotting the dashboard; or a dashboard test breaks after a new State/Input was added. Builds on the generic dash-dashboard skill.'
argument-hint: 'Describe the change: e.g. "add a control to pick the voltage plot phase" or "show battery SOC in the Selected bus tab"'
---

# DistOPF dashboard

A local, single-user Dash 4 app that loads a case, runs OPF or power flow, and
shows the result. Read [dash-dashboard](../dash-dashboard/SKILL.md) for the
general Dash patterns (state + `version` store, `allow_duplicate`, `Patch`,
callback testing); this file covers what is specific to DistOPF.

Needs the optional extra: `uv sync --extra dashboard` (`dash>=4.5.2`). CI
installs it; `tests/test_dashboard.py` skips itself when Dash is missing.

## Run, test, look

```bash
uv run distopf dashboard ieee13 --no-browser          # CASE: built-in name, CSV folder, .dss or .xml
uv run distopf dashboard --port 8060 --no-browser     # no preload; port 8050 default, next free port if taken
uv run python -c "import distopf as opf; r = opf.create_case(opf.CASES_DIR/'csv'/'ieee13').run_opf(); r.dashboard()"
uv run pytest tests/test_dashboard.py --no-cov -q     # ~30 s, ~70 tests
uv run pytest tests/test_dashboard.py -k name --no-cov
uv run ruff check src/distopf/dashboard
```

Tests do not catch layout or CSS problems. After a UI change, start the app
with `--no-browser` as a background process, open the printed URL, and check
the golden path plus a failure path (for example an infeasible run, or
`v_min=1.2`). Stop only the server you started. Try both a single-step case
(`ieee13`) and a multi-step battery case (`ieee123_bat`, `n_steps` 3 or more),
because time slider, Timeseries and Batteries views only appear for those.

## Module map

| File | Responsibility | Rule of thumb |
|------|----------------|---------------|
| `layout.py` | Component tree (`build_layout`), plus the pure helpers that build option lists and summary tables (`objective_options`, `solver_options`, `control_rows`, `summary_tables`, `comparison_summary`, `header_status`) | Ids are the contract with `app.py`. Constants `CASE_INPUTS`, `OVERRIDE_FIELDS`, `ENABLE_OPTIONS`, `*_TAB` live here. |
| `app.py` | `DashboardState`, plain action functions (`load_case`, `run_case`, `resolve_case_source`, `override_note`, `result_archive`), `create_app()` with every callback, `run_dashboard()` | New logic goes in a plain function first, then a thin callback. |
| `figures.py` | `network_figure` (with the selection ring as the last trace), `dashboard_style`, `bus_positions`, `time_steps` | Pure, no Dash imports needed. |
| `compare.py` | `Run`, `MAX_RUNS`, labels | The comparison math is in `distopf.report` / `utils.results_comparison`. |
| `units.py` | per-unit -> kV/kW/kVAr copy of a result, axis relabeling | Display only; never feeds back into a solve. |
| `solver_log.py` | `SolverLog`: messages, solver output, `distopf` logging, tracebacks | Backs the "Solver log" tab. |
| `file_dialog.py` | tkinter file/folder picker | Raises `RuntimeError` with no display. |
| `assets/dashboard.css`, `logo.svg` | Theme tokens on `:root`, all styling | No hard-coded colors; use the tokens. |

Plots, summary rows and comparison tables are **not** in the dashboard
package. They come from the library so scripts and the static HTML report
get the same output:

- Result tabs: `distopf.report.report_tabs(result, t)` returns `{tab title: build()}`; `comparison_tabs(runs, baseline, t, primary=...)` is the overlay version. The dashboard adds Summary, Selected bus and Solver log itself and removes the report's "Network" tab (the network is always visible).
- Summary data: `case_summary_rows`, `run_rows`, `totals_table`, `solver_rows`, `comparison_table` in `distopf.report`.
- Plots: `distopf.plot` (`plot_network(line_width=...)`, `plot_bus_timeseries`, `plot_system_timeseries`) and `PowerFlowResult.plot_*` methods.
- Objectives, solver capabilities, problem class: `distopf.solver_support`. Backends/formulations/solvers: `distopf.api` (`formulation_wrappers()`, `available_solvers()`).

## How the pieces connect

- `DashboardState` (server-side) holds `case`, `result`, `opf_result`, `exact_results`, pins, baseline and the log. It is correct for one local user; do not share it between sessions.
- `Store("version")` is bumped by `load_or_run`, the exact-view switch, pin/unpin and baseline choice. `refresh_views`, `render_tab`, `draw_network` and the notes listen to it.
- `Store("case-dirty")` is set by `mark_case_dirty` when any `CASE_INPUTS` field changes. **Run** reloads the case when dirty, so edits made after Load are not silently ignored.
- `result_view(show_exact, method)` maps the "Validate with exact power flow" controls to `"opf"`, `"fbs"` or `"opendss"`. `state.show(view)` solves the exact power flow of the OPF setpoints once and caches it; the Summary shows both solves.
- Failures: `_record_failure` marks `"infeasible"` (header chip only) or `"failed"` (also opens the Solver log tab). Messages never go in the sidebar status for errors.
- Backends: `LEGACY_BACKENDS = ("matrix", "matrix_bess")` are not offered. Formulations only matrix can run are dropped by `dashboard_formulations()`.
- Case windows: Start step, End step and Steps are linked (`link_step_fields`). Time labels are clock times via `_clock_label(step, delta_t)`.

## Recipes

### Add a sidebar control that affects a run

1. `layout.py`: add the component with a lowercase-hyphen id, inside the right card (`_case_card`, `_modify_card`, `_run_card`). Use `_field`, `_number`, `_dropdown`, `_segmented`.
2. If it changes the **loaded case** (not just the run), add `("my-id", "value")` to `CASE_INPUTS` so Run reloads when it is edited.
3. `app.py`: add `State("my-id", "value")` to `load_or_run` and a parameter in the same position. Pass it to `load_case(...)` (case-level) or `run_case(...)` (run-level). Put the actual logic in those plain functions, with validation that raises `ValueError` and a clear message.
4. If the case supports the matching `Case.modify` / `create_case` argument, use it. Do not mutate the user's case in a run: `run_case` applies per-run overrides through `Case.run_opf(gen_control=..., bat_control=...)`.
5. **Update `tests/test_dashboard.py`:** `_press()` and `_case_fields()` build the positional State list and have comments listing the order; add the new value in the same position or every callback test fails with a payload mismatch. Add a test for the plain function.
6. If the label of a kept run should mention it, extend `case_label` in `compare.py`.

### Add an objective, formulation, backend or solver

Do it in the library (`solver_support.py`, `api.py` registries), not the dashboard. The dashboard reads `formulation_objectives`, `problem_class`, `solver_supports`, `formulation_wrappers` and `available_solvers`, so the dropdowns, greyed-out solvers and Run-disable logic follow. In the dashboard only add display names: `FORMULATION_LABELS`, `BACKEND_LABELS`, `SOLVER_LABELS` in `layout.py`, and `default_solver()` if the wrapper has a new default. A target objective needs an entry in `solver_support.TARGET_SIZES` so the Target field appears and `parse_target` validates it. See [model-parity](../model-parity/SKILL.md) if the objective is a model change.

### Add or change a result tab

1. Add the plot to the library: a `PowerFlowResult.plot_*` method or `distopf.plot` function that returns a `go.Figure`.
2. Register it in `distopf.report.report_tabs` (and `comparison_tabs` if it can overlay runs). The dashboard picks up every entry automatically, via `refresh_views` and `render_tab`.
3. If the tab depends on the time slider, add its name to `TIME_STEP_TABS` in `app.py`; if it depends on the bus or other input, extend `_selection_inputs`. Otherwise `render_tab` skips redraws for that tab when only the selection changed.
4. Figures go through `styled()` -> `dashboard_style` and, in physical units, `relabel_units`. Label axes with `(p.u.)` so the relabeler can convert it (it infers kV / kW / kVAr / kVA from the axis text). If you add a power or voltage table the dashboard should scale, add it to `_POWER_TABLES` in `units.py`.
5. Test it: `tests/test_report.py` for the tab builder, `tests/test_dashboard.py` for the dashboard wiring (see `test_bus_plot_axes_name_each_quantity_and_unit`, `test_exact_power_flow_view_keeps_the_batteries_tab`).

### Add a summary row or table

Add rows in `distopf.report` (shared with the static report), then render in `layout.summary_tables`. Honor the `units` argument: the result passed in is already converted, but labels and totals depend on `per_unit`.

### Add a network option

Network options go to `figures.network_figure` and from there to `distopf.plot.plot_network`. Keep the selection ring as the **last** trace, and keep `draw_network` free of per-click work: bus selection moves the ring with a `Patch` (`show_selected_bus`). `uirevision=1` keeps zoom and pan across redraws. Current-based line widths (`i`, `i2r`, `i2x`) need `result.currents`; `line_width_options` disables them otherwise, and `draw_network` falls back to `p`.

### Add or restyle components

Edit `assets/dashboard.css` only; use the tokens. The segmented control, tab bar and check lists override Dash 4 internals (`.dash-options-list-option`, `.tab`, `.tab--selected`); keep selectors at least as specific as the existing ones, and re-check them in the browser after a Dash upgrade. The sidebar is 300 px, the layout stacks below 1200 px.

## Conventions and traps specific to this repo

- **Per-unit everywhere in the library.** Physical units are a display conversion in `units.py`, available only when the case has one `s_base` and `v_ln_base` (`can_show_physical`). Always go through `display_units()` so unavailable physical units fall back to per-unit.
- **A power flow result has no solver status.** `_run_message` treats any `result_type` other than `"opf"` (`"pf"`, `"fbs"`) as a power flow; do not read `termination_condition` for it.
- **Batteries only work with Pyomo and CVXPY**; the legacy matrix backends are hidden. SOC is a fraction of energy capacity; the dashboard's Starting SOC field is percent and divides by 100 in `load_case`.
- **An exact power flow result lacks SOC**; `state.show` copies it from the OPF result. Do the same for any other quantity the power flow does not track.
- **Infeasible is an outcome, not a crash.** `result.converged` is False; show it in the header chip. Do not add a traceback or an error tab for it.
- **Do not change what `Case` stores when running.** Per-run control overrides use `gen_control=` / `bat_control=` on `run_opf`; `control_variable=` is deprecated.
- **Kept runs hold references** to `PowerFlowResult` objects; never mutate a result after it is shown (copy it, as `to_physical_units` does).
- **Pattern-matching buttons** (`unpin`, `download-pin`, `baseline-select`) must check the clicked value / change before acting; see `update_pins`, `download_results`, `choose_baseline`.
- **Don't write case data into the repo while testing the dashboard** (see the case-data commit policy: never commit `*_validate` / `*_tuned` case dirs).
- Follow `AGENTS.md` coding rules: small pure functions, no blanket try/except. The only broad `except Exception` blocks are at callback boundaries (`load_or_run`, `switch_result_view`, `render_tab`), where they log, record the failure and keep the app alive.

## Checklist before reporting done

- [ ] Logic lives in a plain function with a unit test; callback is thin.
- [ ] New `State`/`Input` added to the test helpers (`_press`, `_case_fields`, `_post_callback` payloads).
- [ ] `uv run pytest tests/test_dashboard.py --no-cov -q` passes; also `tests/test_report.py` and `tests/test_comparison_report.py` if `report.py` or `plot.py` changed.
- [ ] `uv run ruff check src/distopf/dashboard` has no new findings.
- [ ] Checked in a browser: single-step and multi-step case, per-unit and physical units, two kept runs compared, one failing run.
- [ ] No new hard-coded colors; no plotting code duplicated from the library.
