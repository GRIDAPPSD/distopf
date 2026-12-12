from distopf.pyomo_models.common.protocol import LindistModelProtocol
from distopf.pyomo_models.common.results import PyoResult
from pyomo.common.tee import capture_output
import pyomo.environ as pyo
import time
import warnings
from io import StringIO


def solve(
    model: LindistModelProtocol,
    solver="ipopt",
    duals=True,
    verbose=False,
    solver_options: dict | None = None,
) -> PyoResult:
    """Solve a built model.

    ``solver_options`` are passed to the solver as-is, so the names are the
    solver's own, e.g. ``{"time_limit": 10, "mip_rel_gap": 0.01}`` for
    ``appsi_highs`` or ``{"TimeLimit": 10, "MIPGap": 0.01}`` for ``gurobi``.

    A run that stops at the solver's time limit with a feasible solution is
    accepted with a warning; the best solution found is loaded into the model.
    """
    if solver is None:
        solver = "ipopt"
    if duals:
        model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    # Solve the model
    solver_factory = pyo.SolverFactory(solver)
    if solver == "gurobi":
        solver_factory.options["NonConvex"] = 2
        solver_factory.options["FuncNonlinear"] = 1
    if solver_options:
        solver_factory.options.update(solver_options)

    buf = StringIO()
    t0 = time.perf_counter()
    with capture_output(buf):
        if solver == "mindtpy":
            results = solver_factory.solve(
                model,
                tee=True,
                strategy="OA",
                mip_solver="appsi_highs",
                nlp_solver="ipopt",
            )
        else:
            results = solver_factory.solve(model, tee=True)
    solve_time = time.perf_counter() - t0
    log = buf.getvalue()

    # appsi solvers raise their own error when no feasible solution was found, so
    # reaching here at the time limit means the best solution is loaded.
    stopped_at_time_limit = (
        results.solver.termination_condition == pyo.TerminationCondition.maxTimeLimit
    )
    if results.solver.status != pyo.SolverStatus.ok and not stopped_at_time_limit:
        raise ValueError(
            f"Solver status '{results.solver.status.value}', termination "
            f"'{results.solver.termination_condition.value}'.\n{log[-3000:]}"
        )
    if stopped_at_time_limit:
        warnings.warn(
            "Solver stopped at its time limit; using the best solution found "
            f"(objective bound {results.problem.lower_bound}, "
            f"best objective {results.problem.upper_bound}).",
            stacklevel=2,
        )

    obj_value = pyo.value(model.objective)
    if verbose:
        print("Optimization successful!")
        print(f"Objective value: {obj_value}")
    res = PyoResult(
        model,
        results,
        solve_time=solve_time,
        log=log,
        objective_value=obj_value,
        extract_duals=duals,
    )
    return res
