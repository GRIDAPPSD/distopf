---
name: dash-dashboard
description: 'Build or extend a local interactive Plotly Dash (4.x) dashboard in Python: module layout, layout/callback/state design, partial figure updates, dynamic controls, error handling, CSS theming, and callback testing without a browser. Use when: creating a new Dash app or dashboard, adding controls/tabs/graphs/callbacks to one, debugging Dash callback behaviour (duplicate outputs, pattern-matching buttons firing on re-render, circular updates, slow redraws), styling dcc components, or writing tests for a Dash app. For the DistOPF dashboard itself use distopf-dashboard.'
argument-hint: 'Describe the dashboard or change: e.g. "add a tab that compares two runs" or "new Dash app to explore a CSV of sensor data"'
---

# Build a Dash dashboard

Generic guidance, learned while building the DistOPF dashboard
(`src/distopf/dashboard/`, see [distopf-dashboard](../distopf-dashboard/SKILL.md)
for a worked example). Written for Dash 4.x (`dash>=4.5`). Follow the repo's
coding rules in `AGENTS.md`: simplest thing that works, no speculative
abstractions.

## When to use

- Starting a new Dash app, or adding a control, tab, graph or callback to one.
- A callback misbehaves: fires twice, fires on page load, loops, redraws too much, or two callbacks need the same output.
- Dash components look wrong and need CSS.
- You need tests for callbacks.

## Step 1: Decide the shape before writing code

Ask (or infer and state) these four things; they decide the design:

| Question | Typical answer | Consequence |
|----------|----------------|-------------|
| Who uses it? | One person, local machine | Server-side state is fine (see Step 3). Multi-user or deployed: keep state in `dcc.Store` or a database, never in module globals. |
| What is the data flow? | Inputs -> expensive compute -> several views | One "compute" callback writes a version counter; views listen to it. |
| What can fail? | Solver/IO/parsing | Failures must show in the UI, not as a blank 500 (Step 5). |
| How is it launched? | CLI, Python call, notebook | One `run_dashboard()` function; CLI and notebooks call it. |

Prefer plain Dash. Add `dash-bootstrap-components` or similar only if the user asks; hand-written CSS in `assets/` was enough for a full-featured app and has no extra dependency.

## Step 2: Module layout

Split by responsibility, not by tab. Keep each file small and cohesive.

```
mydash/
  __init__.py     # import guard for the optional dependency; exports run_dashboard
  layout.py       # build_layout(): component tree only. Component ids are the contract.
  app.py          # create_app(): state + callbacks. run_dashboard(): server start.
  figures.py      # pure functions: data -> go.Figure
  <domain>.py     # pure helpers (units, labels, log, file dialogs...)
  assets/         # *.css and images, auto-served by Dash
```

Rules that paid off:

- **Pure functions first.** Anything that is not wiring (load data, run a job, build a figure, format a label, convert units) is a plain function with plain arguments and a return value. The callback only reads inputs, calls the function, and returns outputs. Those functions are testable without a server.
- **Reuse the core library's plotting and summary code.** If the app needs a plot the library lacks, add it to the library (so scripts and reports get it too) and call it from the dashboard. Do not grow a second plotting stack in the app.
- **Ids are the contract between `layout.py` and `app.py`.** Use lowercase-hyphen ids (`run-button`). Share multi-use id lists through constants in `layout.py` (for example the list of inputs that define "the loaded data") instead of retyping them.
- **Optional dependency guard** in `__init__.py`:

  ```python
  try:
      import dash  # noqa: F401
  except ImportError as exc:
      raise ImportError("The dashboard needs Dash. Install it with `pip install pkg[dashboard]`.") from exc
  ```

  Put Dash in an optional extra and import `mydash` lazily inside the CLI command / method that launches it, so the main package imports without Dash.

## Step 3: State and refresh

For a local single-user tool, keep the heavy objects (loaded data, results) server-side in one dataclass owned by `create_app()` and closed over by the callbacks. Do **not** put large objects in `dcc.Store`: they are serialized to the browser on every callback.

```python
@dataclass
class DashboardState:
    data: Optional[Data] = None
    result: Optional[Result] = None

def create_app(data=None, result=None) -> Dash:
    state = DashboardState(data=data, result=result)
    app = Dash(__name__, title="My Dashboard", assets_folder=str(Path(__file__).parent / "assets"))
    app.layout = build_layout(data, initial_version=1 if data is not None else 0)
    app.state = state          # lets tests and notebooks inspect it
    ...
    return app
```

Because the server-side state changes without any component changing, add a
`dcc.Store(id="version", data=0)` and have the compute callback return
`version + 1`. Every view that depends on the state takes `Input("version", "data")`.
This is the single refresh signal; resist adding one store per view.

Put methods that mutate state on the dataclass (`state.pin_current()`, `state.show(view)`) so they can be unit tested too.

## Step 4: Callback patterns

### Declare every writer of an output

Two callbacks writing the same output need `allow_duplicate=True` on the second **and** `prevent_initial_call=True`:

```python
@app.callback(Output("status", "children", allow_duplicate=True), ..., prevent_initial_call=True)
```

### Which input fired

Use `ctx.triggered_id` (a string, or a dict for pattern-matching ids) and `ctx.triggered_prop_ids` (dict `"id.prop" -> id`). One callback can serve a Load button and a Run button this way.

### Pattern-matching buttons fire on re-render

When a list of buttons is rebuilt (`{"type": "unpin", "index": ALL}`), the new buttons fire the callback with `n_clicks=None`. Guard with the value, not just the id:

```python
trigger = ctx.triggered_id
if isinstance(trigger, dict) and ctx.triggered[0]["value"]:   # a real click
    ...
else:
    return no_update
```

The same applies to pattern-matching dropdowns: compare with the stored value and return `no_update` if unchanged, otherwise the re-render loops.

### Dependent dropdowns: keep the user's choice if still valid

```python
def update_wrappers(formulation, current):
    allowed = compatible[formulation]
    return options_for(allowed), current if current in allowed else allowed[0]
```

Pass `current` as `State`, not `Input`, or the callback re-triggers itself.

### Explain, don't hide, unavailable choices

Grey options out with `{"label": ..., "value": ..., "disabled": True}` and add a short note ("no installed solver supports X"). When the callback must switch the user's choice, say so in the note. Silent switches look like bugs. Disable the Run button when no valid combination exists.

### Show/hide with `style`, do not rebuild

Toggle sections with a callback returning `{"display": "none"}` / `{}`. Keep the component in the tree so its value survives and other callbacks can still read it.

### Linked fields (start / end / count)

Make one callback own both directions, branch on `ctx.triggered_id`, and return `no_update` for the field that was edited. Add `debounce=True` to inputs where partial typing is meaningless.

### Dirty flag instead of a hard "Load first" rule

If a Run should pick up edited form fields, keep a `dcc.Store("case-dirty")` set to `True` by a callback whose inputs are the list of form fields (a shared constant), and cleared by the load/run callback. Run reloads when dirty.

### Avoid redrawing big figures

- Move a marker/highlight with `Patch()` and write to `patch["data"][i]["x"]`, not a whole new figure. Keep the highlight as the **last trace** so it draws on top, and find its index by trace name.
- Set `fig.update_layout(uirevision=1)` so zoom and pan survive redraws.
- A callback with many inputs (tab, selected item, slider, version) runs on every change. At the top, look at `ctx.triggered_prop_ids`, and return `no_update` when only an input this tab ignores changed. **Test the page-load case**: on load Dash sends one call with several inputs changed, and a too-eager shortcut returns nothing and leaves the tab blank.

### Tabs

Rebuild `dcc.Tabs` children from state, but keep the current tab if it still exists. Render tab content in one `tab-content` callback keyed by tab value; it is simpler than one callback per tab.

### Multi-output callbacks

Build the `Output(...)` list with a comprehension when outputs are regular, and return a flat list in the same order. When a helper produces a tuple for one component (`header_status` returns `(text, class)`), splat it into the return.

## Step 5: Errors at the UI boundary

Callbacks are the boundary. Wrap only the risky operation (load, solve, draw), not the whole function:

```python
try:
    state.result = run_job(...)
except Exception as exc:
    logger.exception("Run failed")
    state.log.add_error("Run failed", exc)     # traceback goes to a Log tab
    return version + 1, ""                      # the sidebar stays clean
```

- Keep a **log tab** (a `html.Pre` styled as a terminal) fed by run messages, captured `logging` records and tracebacks, with a line cap. Open it automatically on an unexpected failure.
- Separate **expected** outcomes (infeasible, no data) from **unexpected** ones: expected ones only color a status chip; unexpected ones also open the log.
- When drawing a tab can fail, return `html.P(f"Could not draw {tab}: {exc}", className="error hint")` instead of letting Dash return a 500.
- Do not catch broadly anywhere else.

## Step 6: Styling

One `assets/<app>.css` file; Dash loads it automatically. Define tokens on `:root` (`--bg --card --border --text --muted --accent --ok --bad --warn --radius --gap`) and use them everywhere.

- **Shell:** header + `grid-template-columns: 300px minmax(0, 1fr)` body with `height: calc(100vh - header)`. The sidebar scrolls (`overflow-y: auto`), its Run button sits in a sticky footer. The main area is cards. Add one `@media (max-width: 1200px)` rule that stacks everything and lets the page scroll.
- **Components:** small helpers in `layout.py` (`_field(label, component, note_id)`, `_card(title, *children)`, `_number(...)`, `_dropdown(...)`, `_segmented(...)`) keep the tree readable and the look consistent.
- **Dash 4 component CSS is specific.** Options in `dcc.RadioItems` / `dcc.Checklist` render as `label.dash-options-list-option`; Dash styles margins, hover and focus on them. To restyle (for example a segmented control), your selectors must be *more* specific than Dash's (`.segmented .dash-options-list-option.dash-radioitems-inline.selected`) and may need `!important` for tabs. Check the rendered DOM in the browser's inspector rather than guessing class names, and set a minimum Dash version in the extra (`dash>=4.5.2` here) because these class names are not a stable API.
- **Loading:** `dcc.Loading(type="dot")` around the status text. For big graphs dim instead of hiding: `[data-dash-is-loading="true"].network { opacity: .45 }`.
- **Plotly figures:** set `template`, `paper_bgcolor` and `font` in one `style(fig)` function applied to every figure, so charts match the page. Consult the `dataviz` skill for chart colors and palettes.

## Step 7: Features that were worth the effort

- **Per-field "current value" notes** under overrides (`case: 0.6`, or a warning when the data has mixed values), so a blank override is understood to mean "keep".
- **Display units as a view toggle:** convert a *copy* of the data for display, then relabel axis titles, and leave the compute path untouched. Grey out the toggle when conversion is impossible.
- **Compare runs:** pin results (cap the number), label them uniquely, let one be the baseline, and make every tab draw the comparison while anything is pinned.
- **Download results** with `dcc.Download` + `dcc.send_bytes` (a zip built in memory).
- **Native file/folder picker** for a local app: the server is on the user's machine, so `tkinter.filedialog` can return a real path (browser uploads cannot send a folder or files that reference each other). Create the `Tk()` root hidden and `-topmost`, destroy it in `finally`, and raise a clear `RuntimeError` when no display exists; the callback shows it in the status line.
- **Free port:** probe ports with `connect_ex` and use the next free one so several dashboards can run.

## Step 8: Launch

```python
def run_dashboard(data=None, result=None, host="127.0.0.1", port=8050, open_browser=True, **run_kwargs):
    port = free_port(host, port)
    app = create_app(data, result)
    if open_browser:
        threading.Timer(1.0, webbrowser.open, args=[f"http://{host}:{port}/"]).start()
    app.run(host=host, port=port, use_reloader=False, **run_kwargs)
```

`use_reloader=False` is required when the app is preloaded from Python: the reloader restarts the process and loses the preloaded objects. Add a CLI command (`--host --port --no-browser`) and a method on the main result object (`result.dashboard()`) that call it. Computations run synchronously inside callbacks; that is fine for a local tool, and `dcc.Loading` shows progress. Only reach for background callbacks if a run regularly exceeds the browser/proxy timeout.

## Step 9: Test without a browser

1. **Unit-test the pure functions** (load, run, figure builders, labels) directly. Most tests should be here.
2. **Test callbacks through the Flask test client**, exactly as the browser calls them. Dash exposes `/_dash-dependencies` (the callback specs) and `/_dash-update-component`:

   ```python
   def post_callback(client, output_contains, inputs, state, changed):
       deps = client.get("/_dash-dependencies").get_json()
       dep = next(d for d in deps if output_contains in d["output"])
       # build outputs from dep["output"] ("..a.b...c.d.." for multi-output)
       payload = {"output": dep["output"], "outputs": ..., "inputs": [...], "state": [...],
                  "changedPropIds": changed}
       response = client.post("/_dash-update-component", json=payload)
       assert response.status_code == 200
       return response.get_json()["response"]
   ```

   Inputs and states are **positional**, in the order of the callback signature. Keep one helper that builds them, comment the order, and update it whenever a State is added. Then assert on `app.state` (the server-side state) rather than parsing component JSON.
3. **Regression-test the bugs you fix**: page load with many inputs changed, a failed load not raising, re-rendered buttons, a selection-only change not rebuilding a tab (`response == {}`).
4. Use `pytest.importorskip("dash")` at the top of the test module so the suite runs without the optional extra.
5. Finally **look at it**: start the app with `--no-browser`, open the URL, and check the golden path and a failure path. Tests do not catch layout or CSS problems.

## Pitfalls checklist

- [ ] Large objects in `dcc.Store` (use server-side state for a local app).
- [ ] Missing `prevent_initial_call=True` on callbacks that should not run on load.
- [ ] Two callbacks writing one output without `allow_duplicate=True`.
- [ ] A dropdown callback reading its own value as `Input` (loop) instead of `State`.
- [ ] Pattern-matching buttons acted on when `n_clicks` is `None`.
- [ ] A "skip unless relevant" shortcut that breaks the initial multi-input call.
- [ ] Whole-figure redraw for a highlight (use `Patch`, `uirevision`).
- [ ] Reloader on while preloading objects from Python.
- [ ] Exceptions escaping a callback (blank 500) or swallowed without logging.
- [ ] Hard-coded colors in CSS/figures instead of tokens.
- [ ] Dash-version-specific CSS selectors with no minimum version in the extra.
- [ ] Tests that never exercise the callback path.
