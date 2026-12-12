"""solve() passes solver options through and accepts a time-limit stop with a solution."""

import pyomo.environ as pyo
import pytest

import distopf as opf
from distopf import pyomo_models
from distopf.pyomo_models.common import solvers
from distopf.pyomo_models.common.objectives import substation_power_objective_rule

REAL_SOLVER_FACTORY = pyo.SolverFactory  # the tests below replace pyo.SolverFactory

pytestmark = pytest.mark.skipif(
    not REAL_SOLVER_FACTORY("appsi_highs").available(exception_flag=False),
    reason="HiGHS not available",
)

OPTIONS = {"time_limit": 5, "mip_rel_gap": 0.01}


def tap_control_model():
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    model = pyomo_models.create_lindist_model(case, control_regulators=True)
    pyomo_models.set_objective(model, substation_power_objective_rule)
    return model


class FakeAbortedSolver:
    """Real HiGHS solve whose results claim it was aborted for the given reason."""

    def __init__(self, termination=pyo.TerminationCondition.maxTimeLimit):
        self.options = {}
        self.termination = termination

    def solve(self, model, tee=False):
        results = REAL_SOLVER_FACTORY("appsi_highs").solve(model)
        results.solver.status = pyo.SolverStatus.aborted
        results.solver.termination_condition = self.termination
        return results


def test_options_are_passed_to_the_solver(monkeypatch):
    fake = FakeAbortedSolver()
    monkeypatch.setattr(solvers.pyo, "SolverFactory", lambda name: fake)
    with pytest.warns(UserWarning, match="time limit"):
        solvers.solve(
            tap_control_model(), solver="appsi_highs", duals=False, solver_options=OPTIONS
        )
    assert fake.options == OPTIONS


def test_time_limit_with_a_solution_is_accepted_with_a_warning(monkeypatch):
    monkeypatch.setattr(solvers.pyo, "SolverFactory", lambda name: FakeAbortedSolver())
    model = tap_control_model()
    with pytest.warns(UserWarning, match="best solution found"):
        result = solvers.solve(model, solver="appsi_highs", duals=False)
    assert result.objective_value == pytest.approx(pyo.value(model.objective))


def test_other_aborted_runs_still_raise(monkeypatch):
    fake = FakeAbortedSolver(termination=pyo.TerminationCondition.error)
    monkeypatch.setattr(solvers.pyo, "SolverFactory", lambda name: fake)
    with pytest.raises(ValueError, match="aborted"):
        solvers.solve(tap_control_model(), solver="appsi_highs", duals=False)


def test_run_opf_accepts_solver_options():
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    result = case.run_opf(
        "substation_power",
        wrapper="pyomo",
        solver="appsi_highs",
        control_regulators=True,
        solver_options=OPTIONS,
    )
    assert result.voltages is not None
