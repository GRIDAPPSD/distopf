# DistOPF

DistOPF provides an open-source, multi-phase, unbalanced, optimal power flow (OPF) tool for distribution
systems to aid students and researchers. The tool aids users by providing:

- Unbalanced multi-Phase OPF model generators usable with common Python solver packages such as CVXPY and SciPy;

- A platform for creating and benchmarking new algorithms on a set of standard test systems;

- An OpenDSS model importer allowing users to import power system models directly from the OpenDSS model format;

- Model validation with OpenDSS;

- Functions for visualizing results.


The tool is composed of four major parts, 1) model input system, 2) optimization model formulation, 3) OPF solver
interface, and 4) solution output and visualization. Models are described using a set of CSV files that are read in as
Pandas DataFrames. Buses are described in one CSV having columns for loads, base units, and voltage limits. Lines,
switches, and transformers are described in a CSV having columns for each term in the upper diagonal impedance matrix.
Regulators, capacitor banks, and generators each have their own CSV. To aid in model creation and validation, models can
also be created using OpenDSS and converted to the tabular format. The tool provides classes and functions to make it
easy to formulate and solve the power system for new users while being flexible for advanced users to create new models
and algorithms.
The tool has been used to solve a variety of problems including, conservation voltage reduction, power loss
minimization, and generation curtailment minimization, where either generator real or reactive power injections are controlled.

# Installation

## pip install
```
pip install distopf
```

### Optional Extras

| Extra | Install command | Purpose |
|-------|----------------|---------|
| `cim` | `pip install distopf[cim]` | CIM XML file import support (requires pre-release packages `cim-graph` and `gridappsd-python`) |

> **Note:** The `cim` extra depends on pre-release packages. If you do not need CIM file support, a plain
> `pip install distopf` is sufficient. CIM functionality will raise an informative `ImportError` if those
> packages are not installed.

## Developer Installation
To install the latest version from github:
 
1. From the directory you want to keep your DistOPF files, run:

`git clone https://github.com/nathantgray/distopf.git`

3. Create or activate the python environment you want to use.
4. From the directory where the DistOPF package is stored, run:

`pip install -e .`

To also install the optional CIM extra in editable mode:

`pip install -e ".[cim]"`

This installs your local DistOPF package the python environment you activated. The `-e` option enables editable 
mode, which allows you to directly edit the package and see changes immediately reflected in your environment 
without reinstalling. 


# Getting Started
## Using provided cases:
### Unconstrained Power Flow
```python
import distopf as opf
case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123")
result = case.run_pf()
result.plot_network().show(renderer="browser")
```
### DER Curtailment Minimization
```python
import distopf as opf
case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_30der")
case.modify(v_max=1.05, v_min=0.95, gen_mult=10)
result = case.run_opf(objective="curtail_min", gen_control="P")
result.plot_network().show(renderer="browser")
```

## Spatial ENAPP and ADMM solvers

The spatial solvers are available through the public [`Case.run_enapp()`](src/distopf/api.py:590) and [`Case.run_admm()`](src/distopf/api.py:630) methods. Supply an area topology as a JSON-safe dictionary keyed by area name. Each area must define `up_areas`, `down_areas`, and exactly one `up_buses` entry; bus names must match the selected case.

```python
area_info = {
    "area1": {
        "up_areas": [],
        "down_areas": ["area2"],
        "up_buses": ["sourcebus"],
        "down_buses": ["632"],
    },
    "area2": {
        "up_areas": ["area1"],
        "down_areas": [],
        "up_buses": ["632"],
        "down_buses": [],
    },
}
case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
result = case.run_enapp(
    area_info=area_info,
    objective="substation_power",
    parallel=True,
    max_iterations=25,
)
```

Set `parallel=True` to solve the independent area subproblems with multiprocessing. The coordination iterations themselves remain sequential: each iteration waits for all area solves before exchanging boundary messages. Use `parallel=False` for serial execution or when debugging.

Runs made through these methods are recorded by [`record_call()`](src/distopf/utils/call_recorder.py:90). Calling [`PowerFlowResult.save()`](src/distopf/results.py:209) writes `run_config.json`, including the distributed solver, topology, and `parallel` setting, so named-objective runs can be reproduced with [`replay()`](src/distopf/api.py:1165):

```python
result.save("results/ieee13-enapp")
replayed = opf.replay("results/ieee13-enapp/run_config.json")
```

Replay preserves the recorded `parallel` setting for ENAPP and ADMM. Parallel replay requires a normal multiprocessing-capable execution environment; arbitrary custom objective callables and solve/iteration callbacks remain non-replayable because they cannot be reconstructed from JSON.

### Importing OpenDSS models

The DSS importer converts OpenDSS circuits to the tabular case format and can export results for comparison with OpenDSS. Notable options and behavior:

- `delta_to_wye=True` (`create_case`, `create_case_from_dss`, `DSSToCSVConverter`) rewrites 3-phase transformer windings to wye, since the OPF models have no delta model.
- Buses behind open switches only keep the phases that are energized, and switched-off capacitors are skipped.
- Transformer no-load loss and magnetizing current are exported as `g_sh_*`/`b_sh_*` branch columns and used by the forward-backward sweep and the Pyomo and CVXPY models (not the matrix models).

See [docs/dss_converter_old_vs_new.md](docs/dss_converter_old_vs_new.md) for details and validation results.

### Command-line interface

The installed `distopf` command provides human-readable and JSON output for saved runs, user-authored TOML scenarios, and result comparisons. Run `distopf --help` or any subcommand with `--help` for the complete option list.

```bash
distopf inspect results/ieee13-enapp/run_config.json
distopf validate results/ieee13-enapp/run_config.json
distopf run results/ieee13-enapp/run_config.json --output-dir results/replayed
```

Public commands are:

- `run CONFIG [--output-dir DIR] [--verbose] [--json]` runs a JSON `run_config.json` replay artifact or a TOML scenario. Scenario analysis types are `pf`/`power_flow`, `fbs`, `opf`, `enapp`, and `admm`.
- `inspect CONFIG [--json]` displays scenario or replay metadata without solving.
- `validate CONFIG [--json]` checks configuration structure, referenced paths, replayability, and case data.
- `replay-exact-power-flow INPUT_PATH [OUTPUT_PATH] [--overwrite] [--json]` replays saved OPF setpoints through the exact FBS power flow. The output defaults to `INPUT_PATH/exact`; existing output is preserved unless `--overwrite` is supplied.
- `compare LEFT_FOLDER RIGHT_FOLDER [--output-dir DIR] [--nominal-voltage VALUE] [--json]` compares common result CSV tables and writes `comparison.json` plus difference CSVs. `--nominal-voltage` defaults to `1.0` and is used for voltage metrics.
- `compare-exact FOLDER [RIGHT_FOLDER] [--batch] [--depth N] [--workers N] [--output-dir DIR] [--nominal-voltage VALUE] [--json]` compares a result folder with its `exact` FBS replay, creating that replay when needed. With `--batch`, it processes directories exactly `--depth` levels below `FOLDER`; `RIGHT_FOLDER` cannot be combined with `--batch`.

Add `--json` to any command for machine-readable output. Successful commands return `0`; validation failures return `1`; run and comparison runtime failures return `2`.

Use `distopf run --help` for the full scenario format. A minimal `scenario.toml` is:

```toml
[case]
path = "../cases/csv/ieee13"

[analysis]
type = "opf"
objective = "loss"
```

TOML scenarios require only `case.path` and `analysis.type`; `pf`/`power_flow`, `fbs`, `opf`, `enapp`, and `admm` are supported. Case options go directly under `[case]`, modifications under `[case.modifications]`, and ENAPP/ADMM topology under `[analysis.area_info.<area>]`. The `version` field is optional and defaults to `1`.

JSON `run_config.json` files generated by `PowerFlowResult.save()` remain supported as exact replay artifacts. Use `--json` on any subcommand for automation. `inspect` reads metadata without solving. `validate` checks the schema, referenced case directory, replayability, and case data. `run` executes either format and can persist result CSV files and metadata with `--output-dir`. Successful commands return exit code `0`; validation failures return `1`; run/runtime failures return `2`.



## Optimization Wrappers

DistOPF supports multiple optimization wrappers for solving OPF problems:

### Pyomo Wrapper — LinDistFlow (default)
The default Pyomo wrapper uses the LinDistFlow model (`formulation="lindist"`).
- **Model**: Linear approximation of power flow equations
- **Solver**: IPOPT by default (`solver=` selects another Pyomo solver)
- **Devices**: generators, capacitors, regulators and batteries; single- or multi-period
- **Speed**: Fast, suitable for real-time applications
- **Accuracy**: Good for systems with small voltage deviations

```python
import distopf as opf
case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_30der")
result = case.run_opf(wrapper="pyomo", objective="loss")  # formulation="lindist" is the default
```

### Pyomo Wrapper — BranchFlow
The BranchFlow model type uses nonlinear power flow equations with IPOPT or MINLP solvers for higher accuracy.
Use `formulation="branchflow"`.
- **Model**: Nonlinear power flow equations (exact)
- **Solver**: IPOPT (continuous) or MINLP using Gurobi if installed (discrete controls)
- **Speed**: Slower than linear, but more accurate
- **Accuracy**: Nonlinear power flow representation

### Pyomo Wrapper — SOCP Relaxation
The SOCP formulation is a relaxation of the nonlinear BranchFlow model. It uses the same
Pyomo/IPOPT solve path, but replaces the two branch-current equality constraints with
inequality constraints. Use `formulation="socp"`.

- **Model**: BranchFlow model with relaxed current constraints
- **Solver**: IPOPT for continuous problems; MINLP solvers for discrete controls
- **Use case**: Faster or more robust optimization when exact current equalities are not required
- **Wrapper**: Pyomo only; it is not available through the matrix wrappers

```python
import distopf as opf

case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
result = case.run_opf(
    formulation="socp",
    objective="loss",
    solver="ipopt",
)
```

#### Continuous Optimization (IPOPT)
For continuous optimization without discrete controls:

```python
import distopf as opf
case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_30der")
result = case.run_opf(
    formulation="branchflow",
    objective="loss",
    solver="ipopt",
)
```

#### Discrete Controls (MINLP)
Enable regulator tap optimization and capacitor switching with MINLP solvers:

```python
import distopf as opf
case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123")
result = case.run_opf(
    wrapper="pyomo",
    formulation="branchflow",
    objective="loss",
    control_regulators=True,      # Enable regulator tap control
    control_capacitors=True,       # Enable capacitor switching
    initialize="fbs",              # Recommended for discrete controls
    solver="gurobi",               # MINLP compatible solver 
)
```

### Batteries
Batteries are modeled by the default Pyomo wrapper (and the CVXPY wrapper) in
single-period and multi-period runs. Each battery is controlled by its own
`bat_data.control_variable` ("P" when the column is missing), not by
`gen_control`; see [Device control modes](#device-control-modes).

```python
import distopf as opf

# Multi-period: 24 one-hour steps
case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_bat", n_steps=24)
result = case.run_opf(objective="loss_min")
result.soc  # fraction of energy_capacity at the end of each step

# Single period: one 5-minute step starting from a measured state of charge
case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_30der", delta_t=5 / 60)
case.bat_data["start_soc"] = [0.54, 0.44]  # fractions of energy_capacity
result = case.run_opf(objective="voltage_deviation", gen_control="Q")
```

The state of charge follows

    energy_capacity * (soc[t] - soc[t-1]) = charge_efficiency * delta_t * p_charge
                                            - delta_t / discharge_efficiency * p_discharge

with `delta_t` in hours and `soc[-1] = start_soc`. A single-period run sees only
one step, so it does not plan ahead for later steps.

#### Simultaneous charge and discharge
`p_charge` and `p_discharge` are separate non-negative variables, and the model
does not stop both from being positive in the same step. Only the net
`p_discharge - p_charge` reaches the grid, so with efficiencies below 1 an
overlap burns stored energy without changing the grid injection. A solver uses
this when it helps the objective (for example, when SOC is at `max_soc` and the
objective wants the battery to absorb power). It can also return an overlap
when it costs nothing, because the optimum is not unique. Fixing P (control
mode "" or "Q") fixes only the net power, so the split, and therefore the
reported SOC, can still be arbitrary.

After each solve the Pyomo and CVXPY wrappers check for this and issue a
`UserWarning` that names the worst battery and time step. When you see it, the
grid-side results (voltages, flows, net battery power) are valid, but
`p_charge`, `p_discharge` and `soc` are not physically achievable. Options to
prevent the overlap are listed in [docs/planned_work.md](docs/planned_work.md).

### Legacy Matrix Wrappers
The `matrix` (single-period) and `matrix_bess` (multi-period with batteries)
wrappers are kept for backward compatibility only. Use the default Pyomo
wrapper for new work, including batteries. The matrix wrappers do not accept
the `device_name`/`bus_name` table format and do not run the input validation
used by the Pyomo and CVXPY wrappers.

#### Wrapper Comparison
| Feature | Pyomo (default) | CVXPY | Matrix (legacy) | Matrix BESS (legacy) |
|---|---|---|---|---|
| Formulations | LinDistFlow, BranchFlow, SOCP | LinDistFlow, BranchFlow (needs `distopf[nlp]`), SOCP, SDP | Single-period LinDistFlow | Multi-period LinDistFlow |
| Batteries | Yes | Yes | No | Yes |
| Default solver | IPOPT | Chosen by CVXPY | CLARABEL | CLARABEL |

`Case.run_opf()` uses the Pyomo wrapper unless `wrapper=` or a `formulation`
selects another one. Solver availability depends on what is installed.

#### Solver Requirements
- **IPOPT**: Install via `conda install -c conda-forge ipopt`. On Ubuntu, `apt-get install coinor-libipopt-dev` only installs headers and shared libraries; it does not provide the `ipopt` executable that Pyomo's `SolverFactory("ipopt")` expects.

### Optimization Objectives

DistOPF supports multiple optimization objectives for distribution system OPF:

| Objective | String | Supported Wrappers | Description |
|-----------|--------|-------------------|-------------|
| **Loss Minimization** | `"loss"`, `"loss_min"` | Matrix, Matrix BESS, Pyomo | Minimize distribution losses (most common) |
| **Substation Power** | `"substation"`, `"substation_power"` | Pyomo | Minimize power imported from substation |
| **Voltage Deviation** | `"voltage_deviation"` | Pyomo | Minimize deviations from nominal voltage (1.0 p.u.) |
| **Generation Curtailment** | `"curtail"`, `"curtail_min"`, `"curtailment"` | Matrix, Matrix BESS, Pyomo | Minimize DER curtailment |
| **Cost Minimization** | `"cost"`, `"cost_min"` | Pyomo | Minimize energy procurement cost from the swing bus; requires price data and a time horizon |

#### Cost Minimization with Price Data

To use cost minimization, add an hourly `price` column to the case schedules (in $/MWh):

```python
import pandas as pd
import distopf as opf

case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_30der", n_steps=24)

# Add hourly electricity prices
case.schedules['price'] = [38, 35, 34, 32, 30, 32, 38, 45, 52, 58, 62, 65,
                            68, 65, 62, 58, 55, 60, 75, 82, 78, 65, 50, 42]

# Run OPF minimizing energy cost
result = case.run_opf(objective="cost")
print(f"Total energy cost: ${result.objective_value:.2f}")
```

### Result Fields

`PowerFlowResult` uses descriptive field names. Short aliases are also accepted for backward compatibility. Fields are optional: availability depends on the analysis, backend, case devices, and requested options.

Core fields include `voltages`/`voltage_magnitudes`, `voltage_angles`, active and reactive power flows, active and reactive generation, and active and reactive loads. FBS results provide `voltage_angles`, `currents`, and `current_angles` (angles are in degrees); these fields can also be present when another backend has computed them.

Battery and device fields include `battery_active_power`, `battery_reactive_power` (per phase, positive is discharge), `p_charge`, `p_discharge` (device totals), and `soc` (fraction of `energy_capacity`); regulator/capacitor-related fields include `tap_ratios`, `reg_taps`, `z_caps`, and `u_caps`, where supported by the selected model. `capacitor_reactive_power` is also available for capacitor outputs. Mixed-integer binary details may remain available through `raw_result` rather than the unified result fields.

| Field Name | Alias |
|---|---|
| `voltages` | — |
| `active_power_flows` | `p_flows` |
| `reactive_power_flows` | `q_flows` |
| `active_power_generation` | `p_gens` |
| `reactive_power_generation` | `q_gens` |
| `active_power_loads` | `p_loads` |
| `reactive_power_loads` | `q_loads` |
| `capacitor_reactive_power` | `q_caps` |
| `battery_active_power` | `p_bats` |
| `battery_reactive_power` | `q_bats` |

#### Plotting and Dual Variables

The public plotting methods return Plotly figures: `plot_voltages(t=None)`, `plot_power_flows(t=None)`, `plot_gens(t=None)`, `plot_batteries()`, `plot_schedules()`, `plot_network(v_min=0.95, v_max=1.05, show_phases="abc", show_reactive_power=False, t=None)`, `plot_voltage_vs_distance(title=..., color_by="algorithm", include_secondary_phases=True, t=None)`, and `plot_line_flow_vs_distance(power_type="active", title=..., color_by="algorithm", include_secondary_phases=True, t=None)`. Methods that require unavailable result data or a case reference raise `RuntimeError`.

When running with `duals=True` using the Pyomo wrapper, dual variables are accessible on the result object. The unified names are:

```python
result = case.run_opf(wrapper="pyomo", objective="loss", duals=True)
result.dual_power_balance_p
result.dual_power_balance_q
result.dual_voltage_drop
result.dual_voltage_limits_lower
result.dual_voltage_limits_upper
```

Dual extraction is Pyomo-only; matrix and FBS results do not populate these fields.

## Using a custom model.
Create CSVs formatted as shown below and store them in a single folder. The csv names must match exactly as shown. 
Column order is not important. 
```
-your_model_directory
   -branch_data.csv
   -bus_data.csv
   -gen_data.csv
   -cap_data.csv
   -reg_data.csv
   -bat_data.csv
```
```python
import distopf as opf
case = opf.create_case(
    data_path="path/to/your_model_directory",
)
```
Or load them as dataframes

```python
import distopf as opf
import pandas as pd
branch_data = pd.read_csv("path/to/your_model_directory/branch_data.csv", header=0)
bus_data = pd.read_csv("path/to/your_model_directory/bus_data.csv", header=0)
gen_data = pd.read_csv("path/to/your_model_directory/gen_data.csv", header=0)
cap_data = pd.read_csv("path/to/your_model_directory/cap_data.csv", header=0)
reg_data = pd.read_csv("path/to/your_model_directory/reg_data.csv", header=0)
bat_data = pd.read_csv("path/to/your_model_directory/bat_data.csv", header=0)
schedules = pd.read_csv("path/to/your_model_directory/schedules.csv", header=0)  # Optional for multi-period cases
case = opf.Case(
    branch_data=branch_data,
    bus_data=bus_data,
    gen_data=gen_data,
    cap_data=cap_data,
    reg_data=reg_data,
    bat_data=bat_data,
    schedules=schedules
)

```

> **Phase naming convention:** Three-phase buses and lines use phases `a`, `b`, `c`.
> Triplex (North American split-phase residential secondary) buses and lines use phases
> `s1` and `s2`, which are the two 120 V legs of a center-tapped single-phase
> transformer. `s1s2` refers to the 240 V line-to-line connection across both legs.

### Units and conventions

- **Per unit.** Powers are per unit on `s_base` (VA): `p_pu = p_kW * 1000 / s_base`.
  The same applies to kvar and kVA. Battery `energy_capacity` is in per-unit
  hours (`kWh * 1000 / s_base`), and `delta_t` is in hours.
- **Per phase or per device.** Load columns in `bus_data` (`pl_a`, `ql_a`, ...)
  and generator columns in `gen_data` (`p_a`, `q_a`, `s_a_max`, ...) are per
  phase. `bat_data` values (`p`, `q`, `s_max`, `energy_capacity`) are device
  totals, which the model splits evenly across the battery's phases.
- **Signs.** Loads are positive for consumption. Generator and battery power is
  positive for injection into the grid, so negative battery `p` means charging.
- **State of charge.** `start_soc`, `min_soc`, `max_soc` and the `soc` result
  are fractions (0 to 1) of `energy_capacity`.
- **Voltage-dependent loads.** With nonzero `cvr_p`/`cvr_q`, `pl`/`ql` is the load
  at 1.0 p.u. voltage and the model scales it with voltage. Set them to 0 to
  treat measured loads as constant power.
- **Device tables.** `gen_data`, `cap_data` and `bat_data` can use the
  `device_name`/`bus_name` format or the legacy format keyed by bus `id`. The
  Pyomo and CVXPY wrappers accept both. Power flow (`run_pf`) and the legacy
  matrix wrappers need the legacy format.

### branch_data.csv

- fb: From bus id number
- tb: To bus id number
- r_aa, r_ab, r_ac, r_bb, r_bc, r_cc: upper-diagonal resistance matrix elements (p.u.) for 3-phase lines
- x_aa, x_ab, x_ac, x_bb, x_bc, x_cc: upper-diagonal reactance matrix elements (p.u.) for 3-phase lines
- r_s1s1, r_s1s2, r_s2s2: resistance matrix elements (p.u.) for triplex (split-phase) lines
- x_s1s1, x_s1s2, x_s2s2: reactance matrix elements (p.u.) for triplex (split-phase) lines
- primary_phase: primary-side phase for center-tap transformer branches (e.g. "a", "b", "c")
- s_a_max, s_b_max, s_c_max: per-phase apparent power limits (p.u.)
- type: overhead_line, switch, transformer, center_tap_xfmr, etc.
- name: other name of line
- status: (for switches) OPEN or CLOSED
- s_base: base VA
- v_ln_base: base line-to-neutral voltage
- z_base: base impedance
- phases: phases present on the line (e.g. "abc", "s1s2", "a")

### bus_data.csv

- id: unique id for each bus (integer starting at 1)
- name: bus name
- pl_a, ql_a, pl_b, ql_b, pl_c, ql_c: active and reactive loads p.u.
- bus_type: SWING or PQ. SWING bus is voltage source
- v_a, v_b, v_c: voltage magnitude p.u. (input parameter for SWING bus. Other not used as input)
- v_ln_base: base line-to-neutral voltage (V)
- s_base: base power (VA)
- v_min, v_max: voltage magnitude limits (p.u.)
- cvr_p, cvr_q: conservation voltage reduction parameters; alternative to ZIP model for voltage dependant loads. (set to
  0 for no voltage dependence)
- pl_s1, ql_s1, pl_s2, ql_s2, pl_s1s2, ql_s1s2: active and reactive loads for triplex (split-phase) buses (p.u.)
- primary_phase: primary-side phase for triplex buses (e.g. "a", "b", "c")
- phases: phases at bus (e.g. "abc", "a", "ab", "s1s2", etc.)

### gen_data.csv

- device_name: unique generator name (legacy format: `id` = bus id, `name` = generator name)
- bus_name: bus the generator connects to; several generators may share a bus
- phases: generator phases (e.g. "abc", "a", "s1s2")
- p_a, p_b, p_c (p_s1, p_s2): available active power per phase (p.u.), before `gen_shape` scaling. Fixed output in control modes "" and "Q"; upper limit in "P" and "PQ".
- q_a, q_b, q_c (q_s1, q_s2): reactive power setpoint per phase (p.u.); used in control modes "" and "P"
- s_a_max, s_b_max, s_c_max (s_s1_max, s_s2_max): apparent-power rating per phase (p.u.)
- q_a_min, q_a_max, ...: reactive power limits per phase (p.u.); default ±s_max
- control_variable: "", "P", "Q" or "PQ" (see [Device control modes](#device-control-modes))
- gen_shape: column of `schedules` that scales `p` at each time step (blank uses `PV` when that column exists)
- cost: cost per unit of active power (default 0)
- balanced: True to dispatch the same P and Q on all of the generator's phases

### cap_data.csv

- device_name: unique capacitor name (legacy format: `id` = bus id, `name` = capacitor name)
- bus_name: bus the capacitor connects to
- q_a, q_b, q_c (q_s1, q_s2): reactive power per phase at 1.0 p.u. voltage (p.u.); scales with voltage squared
- phases: capacitor phases (e.g. "abc")

### bat_data.csv

- device_name: unique battery name (legacy format: `id` = bus id, `name` = battery name)
- bus_name: bus the battery connects to
- phases: battery phases (e.g. "abc")
- s_max: apparent-power rating of the whole device (p.u.)
- energy_capacity: usable energy (p.u. hours)
- start_soc, min_soc, max_soc: fractions of `energy_capacity` (defaults 0.5, 0, 1)
- charge_efficiency, discharge_efficiency: in (0, 1] (default 1)
- control_variable: "", "P", "Q" or "PQ"; "P" when the column is missing (see [Device control modes](#device-control-modes))
- p, q: device-total setpoints (p.u., positive is discharge). `p` is used in control modes "" and "Q" and ignored in "P"/"PQ"; `q` is used in "" and "P".
- q_min, q_max: device-total reactive limits (default ±s_max)
- annual_cycle_limit: validated but not yet used by the model

The OpenDSS importer fills `p`/`q` from the Storage element's solved power (an
idle unit shows its idling losses as small negative `p`) and `start_soc` from
`%stored`. Set `start_soc` from measurements when you have them.

### reg_data.csv

- fb, tb: from and to bus id of the regulated branch
- from_name, to_name: from and to bus names (informational)
- phases: regulated phases
- tap_a, tap_b, tap_c: integer tap position in [-num_taps/2, num_taps/2]; 0 is no tap change
- ratio_min, ratio_max, num_taps: tap range (defaults 0.9, 1.1, 32). The ratio is `1 + tap * (ratio_max - ratio_min) / num_taps`.

Regulator names come from the source model. For example, the EPRI J1 regulator
transformer `regxfmr_B4874` sits on the branch `b4877` to `b4877reg`.

## Case and run_opf Options

### `create_case()` / `Case.__init__()` parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `data_path` | required | Path to CSV directory, `.dss` file, or `.xml` CIM file |
| `start_step` | `0` | Starting time step for multi-period analysis |
| `n_steps` | `1` | Number of time steps (`1` = single-period) |
| `delta_t` | `1.0` | Hours per time step, used in the battery SOC update (e.g. `5/60` for 5-minute steps) |
| `ignore_schedule` | `False` | If True, ignore schedule data; use multiplier 1.0 everywhere |
| `ignore_gen` | `False` | If True, remove all generators |
| `ignore_bat` | `False` | If True, remove all batteries |
| `ignore_cap` | `False` | If True, remove all capacitors |
| `ignore_reg` | `False` | If True, remove all regulators |

When constructing `Case` directly, pass DataFrames instead of `data_path`:
`branch_data`, `bus_data`, `gen_data`, `cap_data`, `reg_data`, `bat_data`, `schedules`.

### `case.modify()` parameters

| Parameter | Description |
|-----------|-------------|
| `v_swing` | Override substation voltage (scalar or 3-element array, p.u.) |
| `v_min` | Override all bus voltage lower limits (p.u.) |
| `v_max` | Override all bus voltage upper limits (p.u.) |
| `gen_mult` | Scale all generator outputs and ratings |
| `load_mult` | Scale all loads |
| `cvr_p` | CVR factor for active power: `cvr_p = (dP/P)/(dV/V)`. ZIP equivalent: `2kz + ki` |
| `cvr_q` | CVR factor for reactive power: `cvr_q = (dQ/Q)/(dV/V)`. ZIP equivalent: `2kz + ki` |
| `gen_control` | Set `control_variable` for every generator: `""`, `"P"`, `"Q"` or `"PQ"` |
| `bat_control` | Set `control_variable` for every battery: `""`, `"P"`, `"Q"` or `"PQ"` |
| `control_variable` | Deprecated alias of `gen_control` |

### Device control modes

Each generator and battery has a `control_variable` column that decides what
the OPF may change:

| Mode | Generators | Batteries |
|---|---|---|
| `""` | P and Q fixed at `p`/`q` | P and Q fixed at `p`/`q` |
| `"P"` | P optimized from 0 to the available `p` (curtailment); Q fixed at `q` | Charge/discharge optimized within `s_max`; Q fixed at `q`; input `p` ignored |
| `"Q"` | P fixed at `p`; Q optimized within the rating left by P | P fixed at `p`; Q optimized within the rating left by P; input `q` ignored |
| `"PQ"` | P (>= 0) and Q optimized within `s_max` per phase | P (either sign) and Q optimized within `s_max / n_phases` per phase |

Generators and batteries use the same inverter limits; a generator uses only
the P >= 0 half, while a battery can also absorb P. In every mode except `""`,
Q is also bounded by `q_min`/`q_max`. In "PQ" mode the rating is a circle, or an
inscribed octagon when `run_opf(..., circular_constraints=False)`.

Override the modes for one run with `run_opf(gen_control=..., bat_control=...)`.
The case is not changed. Use `case.modify(gen_control=..., bat_control=...)` to
change the case itself. The older `control_variable` argument of `run_opf` and
`modify` still works but is deprecated. It applies only to generators, and in
`run_opf` it permanently changes `case.gen_data`.

```python
result = case.run_opf("voltage_deviation", gen_control="Q", bat_control="P")
```

# OpenDSS Interface
You may also run using an OpenDSS model file as input.

```python
import distopf as opf
case = opf.create_case(
    data_path="path/to/your_model_directory/model.dss",
)
```

# CIM XML Interface

To load a power system model from a CIM XML file, install the optional `cim` extra first:

```
pip install distopf[cim]
```

Then pass the path to your `.xml` file:

```python
import distopf as opf
case = opf.create_case(data_path="path/to/model.xml")
```

If the `cim` extra is not installed, calling `create_case` with a `.xml` file will raise:

```
ImportError: CIM file support requires optional dependencies.
Install them with: pip install distopf[cim]
```

# Citing this tool

Gray, Nathan T., Dubey, Anamika, Reiman, Andrew P., "DistOPF: Advanced Solutions for Distribution Optimal Power Flow Analysis - DistOPF v0.2 Documentation," (2025), https://doi.org/10.2172/2999990 
```
@techreport{osti_2999990,
  author       = {Gray, Nathan T. and Dubey, Anamika and Reiman, Andrew P. and Sadnan, Rabayet},
  title        = {DistOPF: Advanced Solutions for Distribution Optimal Power Flow Analysis - DistOPF v0.2 Documentation},
  institution  = {Pacific Northwest National Laboratory (PNNL), Richland, WA (United States)},
  doi          = {10.2172/2999990},
  url          = {https://www.osti.gov/biblio/2999990},
  place        = {United States},
  year         = {2025},
  month        = {03}}


```
R. Sadnan, N. Gray, A. Bose, A. Dubey and K. P. Schneider, "Scaling Distributed Optimal Renewable Energy Coordination in Unbalanced Distribution Systems," in IEEE Transactions on Sustainable Energy, vol. 17, no. 1, pp. 3-15, Jan. 2026, doi: 10.1109/TSTE.2024.3492976.
```
@ARTICLE{10745555,
  author={Sadnan, Rabayet and Gray, Nathan and Bose, Anjan and Dubey, Anamika and Schneider, Kevin P.},
  journal={IEEE Transactions on Sustainable Energy}, 
  title={Scaling Distributed Optimal Renewable Energy Coordination in Unbalanced Distribution Systems}, 
  year={2026},
  volume={17},
  number={1},
  pages={3-15},
  doi={10.1109/TSTE.2024.3492976}}
```