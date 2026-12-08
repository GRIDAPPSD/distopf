# Planned work

Items that are designed or diagnosed but not implemented yet.

## Battery charge/discharge complementarity

Each battery has separate `p_charge` and `p_discharge` variables (both >= 0),
and nothing in the model stops both from being positive in the same time step.
Only the net `p_discharge - p_charge` reaches the grid, so with efficiencies
below 1 the overlap burns stored energy without changing the grid injection.
Solvers use this when it helps the objective (for example when SOC is at
`max_soc` and the objective wants the battery to absorb power). They can also
return an overlap when it costs nothing, because the optimum is not unique.
Fixing P (`control_variable` blank or "Q") fixes only the net, so the overlap
and the reported SOC are arbitrary there as well.

**Current behavior:** the Pyomo and CVXPY wrappers warn after the solve when
`min(p_charge, p_discharge)` exceeds `1e-5` for any battery and step
(`warn_simultaneous_charge_discharge` in `pyomo_models/devices/battery.py` and
`cvxpy_models_performance/devices/battery.py`). The README section
"Simultaneous charge and discharge" explains the warning.

Two modes are planned, selected with one `run_opf` argument (working name
`battery_complementarity`, values `"penalty"` and `"binary"`; the default stays
the current behavior). It would be passed to the model config like
`circular_constraints`.

### `"penalty"`: penalize overlapping power

Add `weight * sum(p_charge + p_discharge) * delta_t` to the objective.

- The problem stays an LP/NLP, so every current solver still works.
- `weight` needs tuning. If it is too small the overlap stays; if it is too
  large it distorts the dispatch.
- The objective value no longer means only the chosen objective. The penalty
  term should be reported separately on the result.

### `"binary"`: exact complementarity

Add a binary `u[d, t]` per battery and step:

    p_charge[d, t]    <= s_max[d] * u[d, t]
    p_discharge[d, t] <= s_max[d] * (1 - u[d, t])

- Exact: a battery either charges or discharges in each step.
- The problem becomes mixed-integer. It needs an MI solver and must fail fast
  through `_check_solver_supports`, like `control_capacitors` and
  `control_regulators`.

### Scope

Both modes must be added to `pyomo_models`, `cvxpy_models` and
`cvxpy_models_performance` with the same constraint names, plus parity tests,
or the CVXPY families must raise `NotImplementedError` until they have them.

## Other known battery issues

- **`annual_cycle_limit`** is validated but not used by any constraint.
- **`ieee13_battery` case** names its battery file `battery_data.csv`, so its
  batteries are not loaded (only `bat_data.csv` is read).

## Problems found while checking the README

- **Fixed batteries can leave IPOPT too few degrees of freedom.** On
  `ieee123_30der`, setting every battery's `control_variable` to `""` makes
  `run_opf` fail with "Problem has too few degrees of freedom" for both
  `loss_min` and `voltage_deviation` (present on `develop` before the
  `bat_control` argument). `ieee123_bat` solves. Not diagnosed yet; a likely
  suspect is that fixed mode adds both `p_bat == p_bat_nom` and
  `p_bat == (p_discharge - p_charge) / n_phases` on every phase.
- **The README curtailment quick-start is infeasible.** `ieee123_30der` with
  `modify(v_max=1.05, v_min=0.95, gen_mult=10)` and `curtail_min` in P mode
  returns "infeasible" (also before these changes).

## Device-table schema in power flow

`run_pf()` (FBS) raises on `gen_data`/`bat_data` tables that use the
`device_name`/`bus_name` schema; only the Pyomo and CVXPY wrappers accept it.
Supporting it in FBS would let users keep one table format for both power
flow and OPF.
