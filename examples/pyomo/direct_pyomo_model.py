"""
Example: Using the Pyomo models directly (no wrapper, no ``case.run_opf``).

``case.run_opf(...)`` hides the model behind a wrapper. This example does each
step by hand so you can inspect and modify the model between steps:

1. Load a ``Case``                       (``create_case``)
2. Build a Pyomo ``ConcreteModel``       (``create_lindist_model``)
3. Set an objective                      (``set_objective`` + objective rules)
4. Add your own constraint with Pyomo    (``pyo.Constraint``)
5. Solve                                 (``solve`` -> ``PyoResult``)
6. Read results                          (DataFrames on ``PyoResult``)

See ``custom_generator_and_factory.py`` for swapping in your own device provider.

Requires the ``ipopt`` executable on PATH.
"""

import pyomo.environ as pyo

import distopf as opf
from distopf.api import create_case
from distopf.pyomo_models import (
    create_lindist_model,
    loss_objective_rule,
    set_objective,
    solve,
)

# --------------------------------------------------------------------------------------
# 1. Load the case
# --------------------------------------------------------------------------------------
case = create_case(opf.CASES_DIR / "csv" / "ieee123_30der", start_step=12, n_steps=1)
s_base_mva = case.bus_data["s_base"].iloc[0] / 1e6

# The case holds plain pandas DataFrames (bus_data, branch_data, gen_data, ...).
# Edit them before building the model. Here the generators can adjust both P and Q.
case.gen_data["control_variable"] = "PQ"

# --------------------------------------------------------------------------------------
# 2. Build the model
# --------------------------------------------------------------------------------------
# Sets, parameters, variables and constraints come from the network and device providers.
# Builder options (thermal_constraints, circular_constraints, ...) are keyword arguments.
model = create_lindist_model(case)

print(f"Buses/phases:      {len(model.bus_phase_set)}")
print(f"Branches/phases:   {len(model.branch_phase_set)}")
print(f"Generator devices: {len(model.gen_device_phase_set)}")
print(f"Time steps:        {len(model.time_set)}")

# --------------------------------------------------------------------------------------
# 3. Set the objective
# --------------------------------------------------------------------------------------
# An objective rule is a function of the model that returns a Pyomo expression.
# ``set_objective`` accepts such a function (or a ``pyo.Objective``) and replaces
# any objective already on the model.
set_objective(model, loss_objective_rule)


# --------------------------------------------------------------------------------------
# 4. Add a custom constraint
# --------------------------------------------------------------------------------------
# Model components are ordinary Pyomo attributes: use model.p_gen, model.v2, etc.
# Here: cap total reactive power from every generator at 0.02 p.u. per phase.
def q_gen_cap_rule(m, device, phase, t):
    return m.q_gen[device, phase, t] <= 0.02


model.q_gen_cap = pyo.Constraint(
    model.gen_device_phase_set, model.time_set, rule=q_gen_cap_rule
)

# --------------------------------------------------------------------------------------
# 5. Solve
# --------------------------------------------------------------------------------------
# ``solve`` attaches duals (duals=True), runs the solver, checks the status and
# returns a ``PyoResult``. Pass ``solver="gurobi"`` etc. to change solvers.
result = solve(model, solver="ipopt", duals=True)
print(f"\nLoss objective: {result.objective_value * s_base_mva:.6f} MW")
print(f"Solve time:     {result.solve_time:.2f} s")

# --------------------------------------------------------------------------------------
# 6. Read the results
# --------------------------------------------------------------------------------------
# Every pyo.Var on the model becomes a DataFrame attribute of the same name.
print("\nVoltage magnitudes (p.u.):")
print(result.voltages.head())
print("\nGenerator active power (p.u.):")
print(result.p_gen.head())
print("\nBranch active power flow (p.u.):")
print(result.p_flow.head())

# Dual values (Lagrange multipliers) are available for any constraint by name.
print("\nDuals of the power balance constraint:")
print(result.get_dual("power_balance_p").head())

# You can also read Pyomo values straight from the solved model.
first_gen = next(iter(model.gen_device_phase_set))
print(f"\nq_gen{(*first_gen, 12)} = {pyo.value(model.q_gen[(*first_gen, 12)]):.5f} p.u.")
