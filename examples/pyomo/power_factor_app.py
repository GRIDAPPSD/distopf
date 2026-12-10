"""
Example: "Power factor" app, minimize |Q_sub| (MILP).

Objective
---------
    min |Q_sub|

Q_sub is the total reactive power flowing through the swing bus (substation). Making it
small pushes the feeder's power factor at the substation toward 1.

Absolute value in the objective
-------------------------------
Pyomo accepts ``abs(q_sub)`` in an objective, but it builds a nonlinear ``AbsExpression``
and linear solvers such as HiGHS reject it (DegreeError). The standard linear
reformulation adds an auxiliary variable ``q_abs`` and two constraints:

    q_abs >= Q_sub
    q_abs >= -Q_sub        then   min q_abs

Minimizing ``q_abs`` pushes it down to the larger of the two bounds, which is |Q_sub|.
The reformulation is exact for a minimization problem.

Controls: inverter Q, regulator taps and capacitor banks. The taps and capacitor
switching are integer variables, so the problem is a MILP.
"""

import pyomo.environ as pyo

import distopf as opf
from distopf.api import create_case
from distopf.pyomo_models import create_lindist_model, solve

HOUR = 12  # one time step at midday

for label, controls_on in (("baseline (no controls)", False), ("power factor app", True)):
    case = create_case(opf.CASES_DIR / "csv" / "ieee123_30der", start_step=HOUR, n_steps=1)
    case.gen_data["control_variable"] = "Q" if controls_on else ""  # inverter Q control
    s_base_mva = case.bus_data["s_base"].iloc[0] / 1e6

    model = create_lindist_model(
        case,
        control_capacitors=controls_on,  # capacitor banks switch on/off (binary)
        control_regulators=controls_on,  # regulator taps (integer through binaries)
        circular_constraints=False,  # linear inverter limits keep this a MILP
    )

    # Total reactive power from the swing bus into the feeder.
    q_sub = sum(
        model.q_flow[fb, tb, phase, HOUR]
        for fb, tb, phase in model.branch_phase_set
        if fb in model.swing_bus_set
    )

    # |Q_sub| reformulated as a linear problem.
    model.q_abs = pyo.Var(domain=pyo.NonNegativeReals)
    model.q_abs_upper = pyo.Constraint(expr=model.q_abs >= q_sub)
    model.q_abs_lower = pyo.Constraint(expr=model.q_abs >= -q_sub)
    model.objective = pyo.Objective(expr=model.q_abs, sense=pyo.minimize)

    result = solve(model, solver="appsi_highs", duals=False)  # duals undefined for MILP

    print(f"{label}")
    print(f"  Q_sub  = {s_base_mva * pyo.value(q_sub):8.4f} MVAr")
    print(f"  q_abs  = {s_base_mva * pyo.value(model.q_abs):8.4f} MVAr (matches |Q_sub|)")
    p_sub = sum(
        pyo.value(model.p_flow[fb, tb, phase, HOUR])
        for fb, tb, phase in model.branch_phase_set
        if fb in model.swing_bus_set
    )
    pf = abs(p_sub) / ((p_sub**2 + pyo.value(q_sub) ** 2) ** 0.5)
    print(f"  P_sub  = {s_base_mva * p_sub:8.4f} MW, power factor = {pf:.4f}")

print("\nRegulator taps chosen:")
print(result.reg_taps)
print("\nCapacitor on/off (u_cap):")
print(result.u_cap)
