"""
Example: "Voltage headroom" app (max-min voltage margin, MILP).

App purpose
-----------
Create voltage headroom across the feeder, so that fluctuations in load and PV output
are less likely to push a bus-phase past a voltage limit between control actions.

Formulation (max-min voltage margin)
------------------------------------
    max  tau
    s.t. tau <= v_max - v        for every bus-phase (and time step)
         tau <= v - v_min

``tau`` is the smallest distance from any bus-phase voltage to its nearest limit.
Maximizing it pushes the worst-off bus-phase as far from both limits as possible.

LinDistFlow models squared voltage ``v2 = v^2``, so the margins here are in ``v2``
units: ``tau <= v_max^2 - v2`` and ``tau <= v2 - v_min^2``. That keeps the problem linear.
The swing bus voltage is fixed by the substation, so it is left out of the margin
constraints (otherwise it would cap ``tau``).

Controllable devices
--------------------
- Inverter reactive power: generators with ``control_variable = "Q"``
  (P is fixed at the available PV power, Q is a decision variable)
- Regulator taps: ``control_regulators=True`` (integer taps via binary variables)
- Capacitor banks: ``control_capacitors=True`` (on/off via binary variables)

Problem type: MILP (solved here with HiGHS; Gurobi also works).
"""

import pandas as pd
import pyomo.environ as pyo

import distopf as opf
from distopf.api import create_case
from distopf.pyomo_models import create_lindist_model, set_objective, solve


# --------------------------------------------------------------------------------------
# The app: max-min voltage margin
# --------------------------------------------------------------------------------------
def add_max_min_voltage_margin(model) -> None:
    """Add ``tau`` and the margin constraints, and set the objective to maximize ``tau``."""
    # Swing bus voltage is fixed, so only the other bus-phases get margin constraints.
    margin_buses = [
        (bus, phase) for bus, phase in model.bus_phase_set if bus not in model.swing_bus_set
    ]

    model.tau = pyo.Var()  # voltage margin in v2 units; free, the constraints bound it

    model.margin_to_v_max = pyo.Constraint(
        margin_buses,
        model.time_set,
        rule=lambda m, bus, phase, t: m.tau <= m.v_max[bus, phase] ** 2 - m.v2[bus, phase, t],
    )
    model.margin_to_v_min = pyo.Constraint(
        margin_buses,
        model.time_set,
        rule=lambda m, bus, phase, t: m.tau <= m.v2[bus, phase, t] - m.v_min[bus, phase] ** 2,
    )

    set_objective(model, pyo.Objective(expr=model.tau, sense=pyo.maximize))


def solve_headroom(case, control_devices: bool):
    """Build the LinDist model, add the headroom app and solve it.

    With ``control_devices=False`` every device is fixed and the model has nothing to
    decide, so ``tau`` is simply the margin the feeder already has. This is the baseline.
    """
    model = create_lindist_model(
        case,
        control_capacitors=control_devices,
        control_regulators=control_devices,
        circular_constraints=False,  # linear (octagon) inverter limits keep this a MILP
    )
    add_max_min_voltage_margin(model)
    return solve(model, solver="appsi_highs", duals=False)  # duals are not defined for MILP


def voltage_range(result, case) -> tuple[float, float]:
    """Lowest and highest voltage magnitude (p.u.) over non-swing buses."""
    swing_names = case.bus_data.loc[case.bus_data["bus_type"] == "SWING", "name"]
    v = result.voltages[~result.voltages["name"].isin(swing_names)]
    v = v[["a", "b", "c"]].apply(pd.to_numeric, errors="coerce")
    return v.min().min(), v.max().max()


# --------------------------------------------------------------------------------------
# Run: baseline (no controls) vs. headroom app (Inv-Q + regulators + capacitors)
# --------------------------------------------------------------------------------------
# One time step at midday (high PV). The same formulation works for more steps; then a
# single ``tau`` is the worst margin over all time steps.
case = create_case(opf.CASES_DIR / "csv" / "ieee123_30der", start_step=12, n_steps=1)

# Baseline: inverters at their scheduled setpoints (no Q control), devices fixed.
baseline_case = create_case(
    opf.CASES_DIR / "csv" / "ieee123_30der", start_step=12, n_steps=1
)
baseline_case.gen_data["control_variable"] = ""
baseline = solve_headroom(baseline_case, control_devices=False)

# Headroom app: inverter Q is a decision variable.
case.gen_data["control_variable"] = "Q"
headroom = solve_headroom(case, control_devices=True)

print(f"{'':<22}{'baseline':>12}{'headroom app':>14}")
print(f"{'tau (v2 margin)':<22}{baseline.objective_value:>12.4f}{headroom.objective_value:>14.4f}")
print()
print(f"{'':<22}{'min':>12}{'max':>14}")
for label, result in (("baseline", baseline), ("headroom app", headroom)):
    v_lo, v_hi = voltage_range(result, case)
    print(f"{label + ' v range':<22}{v_lo:>12.4f}{v_hi:>14.4f}")
print(f"\nSolve time: {headroom.solve_time:.1f} s")

print("\nRegulator taps chosen:")
print(headroom.reg_taps)
print("\nCapacitor on/off (u_cap):")
print(headroom.u_cap)
print("\nInverter reactive power (p.u.), first rows:")
print(headroom.q_gen.head())
