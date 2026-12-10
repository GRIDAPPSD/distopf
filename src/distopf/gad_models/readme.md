# gad_models: device-level Pyomo OPF

`gad_models` is a copy of `pyomo_models` with a **device-level** schema:

- every OpenDSS device is one row with its own `device_name`, and a bus can hold any number of devices of any type, loads included, each with its own load shape;
- multi-phase devices are ganged: one P/Q decision per generator, PV or battery, one tap per regulator, one switch per capacitor;
- independent per-phase control means one single-phase device per phase.

The OpenDSS side is `dss_importer.GadDSSToCSVConverter` (DSS to tables) and `dss_importer.gad_csv_to_dss_converter` (tables to DSS). `pyomo_models`, the old converter and `api.Case` are unchanged. `run_opf`/`Case` are not wired to this package, so build and solve the Pyomo model directly.

## Convert, build, solve

```python
from distopf import CASES_DIR, gad_models
from distopf.dss_importer import GadDSSToCSVConverter

conv = GadDSSToCSVConverter(
    CASES_DIR / "dss" / "ieee123_dss" / "IEEE123Master.dss",
    open_lines=("Line.sw7", "Line.sw8"),  # the network must be radial
)
case = conv.to_gad_case()            # GadCase; case.to_dir(path) / GadCase.from_dir(path)
model = gad_models.create_lindist_model(case)  # control_capacitors=, control_regulators=
gad_models.set_objective(model, gad_models.loss_objective_rule)
result = gad_models.solve(model, "ipopt", duals=False)

result.devices["cap_data"]              # per-device results, keyed by device_name
gad_models.result_setpoints(result, t=0)  # setpoints for FBS / OpenDSS replays
gad_models.to_power_flow_result(result, case)
conv.dss.Circuit.SetActiveElement(result.devices["cap_data"].device_name[0])  # back to OpenDSS
```

- **Converter.** Each converter holds its own circuit, so query it through `conv.dss` and not the global `opendssdirect.dss`.
  - It takes `shape="yearly"|"daily"|"duty"` (the shape property read for every device type) and `schedule_steps`.
  - It warns once when InvControl or StorageController elements are present. They are not converted, because the OPF decides those setpoints.
- **Legacy cases.** Convert them with `gad_models.common.migrate.to_gad_case(case)`.
- **BranchFlow** (`create_nl_branchflow_model`) is nonconvex. Start it from a LinDist solve, and set the current angle differences from a power flow with `gad_models.set_current_angles(model, fbs.current_angles)`. Otherwise they are 0, which makes the mutual-impedance terms wrong. `tests/dss_converter/validation/test_validation_chain.py::solve_branchflow` shows the recipe.

## Data contract (GAD schema v1)

All powers are per-unit on `s_base` **device totals**, split equally over the device's phases. The exception is `load_data`, which keeps per-phase values (loads are not balanced, e.g. the exact wye equivalent of a 1-element delta load).

Phases are taken from `a, b, c, s1, s2`. `device_name` is unique within a table and equals the lowercase OpenDSS full name `<class>.<name>`. Every device table has the columns `device_name, type, bus_name, phases`; regulators have `from_name, to_name` instead of `bus_name`. `[x]` is an optional column with default `x`.

| Table | `type` | Example | Columns |
|---|---|---|---|
| `pv_data` | `pv` | `pvsystem.pv1` | `pmpp`, `s_max`, `irradiance[1]`, `pmpp_limit[1]`, `q[0]`, `q_min[-s_max]`, `q_max[s_max]`, `control_variable[""]`, `pv_shape[""]`, `cost[0]` |
| `gen_data` | `generator` | `generator.g1` | `p`, `s_max`, `p_min[0]`, `p_max[p]`, `q[0]`, `q_min`, `q_max`, `control_variable[""]`, `v_set[blank]`, `gen_shape[""]`, `cost[0]` |
| `bat_data` | `battery` | `storage.b1` | `s_max`, `energy_capacity`, `p_max[s_max]`, `p_charge_max[p_max]`, `p_discharge_max[p_max]`, `min_soc[0]`, `max_soc[1]`, `start_soc[0.5]`, `charge_efficiency[1]`, `discharge_efficiency[1]`, `q_min`, `q_max`, `p[0]`, `q[0]`, `control_variable["P"]`, `annual_cycle_limit[365]` |
| `cap_data` | `capacitor` | `capacitor.c1` | `q` (>= 0, at 1 pu), `status[1]` (initial on/off), `controller[""]` |
| `reg_data` | `regulator` | `transformer.reg1` | `from_name`, `to_name`, `fb`, `tb` (legacy), `tap[0]` (int), `ratio_min[0.9]`, `ratio_max[1.1]`, `num_taps[32]`, `max_tap_change`, `controller[""]`, `v_reg`, `band` |
| `load_data` | `load` | `load.l1` | per-phase `p_{ph}`, `q_{ph}` for each listed phase, `cvr_p[0]`, `cvr_q[0]`, `load_shape[""]`, `status["variable"]`, `load_class`, `num_cust` |
| `bus_data` | | | bus properties only (no `pl_*`, `ql_*`, `cvr_*`, `load_shape`) |
| `branch_data`, `schedules` | | | as in legacy cases, with the schedules convention below |

Notes:

- `soc` values (`min_soc`, `max_soc`, `start_soc`) are fractions of `energy_capacity`.
- `gen_data.v_set` holds the voltage setpoint of an OpenDSS `Model=3` generator, in pu of the bus `v_ln_base`. It is informational and not enforced.
  - Such a generator becomes `control_variable="Q"`: P is fixed at kW, and Q is limited to Minkvar..Maxkvar.
  - `q` is the Q of the converter's current OpenDSS solution, so solve OpenDSS at step `t` before converting (see `dss_importer.validation._convert_at_step`).
- Two regulator columns are only informational: `v_reg` (pu) and `band`.
- **240 V triplex loads** have `phases="s1s2"`, with half of the load on `p_s1`/`q_s1` and half on `p_s2`/`q_s2`.
  - When the halves are equal, the FBS adapter and the OpenDSS writer treat the row as one 240 V load across the legs.
  - When they are unequal, the row is two 120 V loads.
- CVR is per load device. FBS uses a linear model, OpenDSS uses `model=4` (exponential).
- `status="fixed"` loads ignore their shape.
- Status `"OPEN"` branches are left out of the model, FBS and the OpenDSS export.
- Legacy columns are rejected with a clear error, not migrated silently. This covers per-phase columns on balanced device tables (`p_a`, `s_a_max`, `tap_a`, `balanced`, ...) and load columns in `bus_data`. Use `migrate.to_gad_case`.

`GadCase` (`common/case.py`) is a dataclass holding the tables above plus `start_step=0, n_steps=1, delta_t=1`.

### Schedules

The `schedules` table has a `time` column and one column per shape:

- `<shape>` is the lowercase OpenDSS LoadShape name and holds the P multiplier. It is matched exactly, since names may contain `.`.
- `<shape>.q` holds the Q multiplier. Without it, Q uses the P multiplier.
- There is no `<shape>.p`; `migrate` renames legacy `.p` columns.
- A blank shape, or a load with `status="fixed"`, means multiplier 1.
- PV available power is `pmpp * irradiance * pv_shape(t)`, capped at `pmpp_limit * pmpp`.

## Validation chain (`distopf.dss_importer`)

Each leg uses the tool that the previous leg validated. Every leg returns a `PowerFlowError`: max/mean voltage error per phase, max P/Q flow error, the worst bus and the match counts.

| Leg | Function | Compares | Typical error |
|---|---|---|---|
| L1 converter | `conversion_error(dss_file, converter="gad", t, open_lines)` | FBS on the converted case vs OpenDSS on the original model | equal to the old converter, e.g. 4e-4 pu V on ieee123_30der |
| L2 FBS | `fbs_vs_opendss(gad_case, t, setpoints=None)` | FBS (`to_fbs_case`) vs OpenDSS on the GAD writer's export | 1e-6 to 2e-4 pu V |
| L3 OPF | `opf_vs_fbs(gad_case, result, t=None)` | OPF voltages/flows vs FBS with the OPF setpoints | LinDist 2e-3 pu V; BranchFlow 5e-4 pu V |

- The writer also gives the inputs for an OpenDSS replay of the OPF.
  - `gad_case_to_dss(gad_case, path, t, setpoints)` writes the case.
  - `run_opendss_gad(gad_case, setpoints, t)` solves it and returns a network result plus per-device read-back frames keyed by `device_name`.
- `to_fbs_case(gad_case, t, setpoints)` (`common/fbs_case.py`) folds one time step into a legacy single-step `Case` for FBS. It applies the schedules, setpoints, capacitor states and taps.
- The bounds and their known causes are in the docstrings of `tests/dss_converter/validation/test_conversion_error.py` and `test_validation_chain.py`.

## Limits and what is not mapped

- **Networks.** Only radial networks are supported: open normally-open ties with `open_lines`.
- **Delta devices.**
  - Delta loads are converted exactly, as per-phase wye values.
  - A 1-element delta capacitor, generator, PV or battery is split equally over its two phases, which is approximate, and the converter warns.
- **Controllers.**
  - Capacitors with `NumSteps > 1` raise an error.
  - InvControl and StorageController are not converted (warning).
  - CapControl and RegControl settings are kept only as `controller`, `v_reg` and `band`.
- **Not mapped:**
  - machine dynamics;
  - PV temperature/efficiency curves, `%cutin`/`%cutout`, `wattpriority`;
  - `vminpu`/`vmaxpu` load model switching;
  - LDC `R`/`X` and `reversible`;
  - InvControl curves.
- **Known model gap.** The BranchFlow voltage-drop equation subtracts the `|Z|^2 l` terms instead of adding them, the same as in `pyomo_models`. On a balanced line this gives 3.9e-3 pu against 3e-8 with the sign flipped. See the strict xfail in `test_validation_chain.py`.
- **Not ported to this package:** `run_opf`/`Case` wiring, the CVXPY mirrors, and the `mpssd`/`capacity_expansion` extensions (copied, but not wired or tested).
