"""Objective lists, problem classification and solver capability lookups."""

import pytest

import distopf as opf
from distopf.solver_support import (
    TARGET_SIZES,
    WRAPPER_OBJECTIVES,
    parse_target,
    problem_class,
    solver_supports,
)


@pytest.mark.parametrize(
    ("formulation", "objective", "mi_controls", "wrapper", "expected"),
    [
        ("lindist", "loss_min", [], "pyomo", "QP"),
        ("lindist", "substation_power", [], "pyomo", "LP"),
        (None, "cost_min", [], "cvxpy", "LP"),
        # curtail_min is linear in the provider models, quadratic in matrix.
        ("lindist", "curtail_min", [], "pyomo", "LP"),
        ("lindist", "curtail_min", [], "matrix", "QP"),
        ("lindist", "substation_power", ["capacitors"], "pyomo", "MILP"),
        ("lindist_cap_reg_mi", "loss_min", [], "matrix", "MIQP"),
        ("lindist_cap_mi_mp", "none", [], "matrix_bess", "MILP"),
        ("branchflow", "loss_min", [], "pyomo", "NLP"),
        ("branchflow", "loss_min", ["regulators"], "pyomo", "MINLP"),
        ("socp", "voltage_min", [], "pyomo", "SOCP"),
        ("sdp", "loss_min", [], "cvxpy", "SDP"),
        ("lindist", "made_up", [], "pyomo", "QP"),  # unknown counts as quadratic
    ],
)
def test_problem_class(formulation, objective, mi_controls, wrapper, expected):
    assert problem_class(formulation, objective, mi_controls, wrapper) == expected


@pytest.mark.parametrize(
    ("wrapper", "solver", "problem", "expected"),
    [
        ("pyomo", "ipopt", "NLP", True),
        ("pyomo", "ipopt", "MIQP", False),
        ("pyomo", "highs", "LP", True),
        ("pyomo", "appsi_highs", "QP", False),
        ("pyomo", "gurobi", "MINLP", True),
        ("matrix", "clarabel", "SOCP", True),
        ("matrix", "CLARABEL", "MILP", False),
        ("cvxpy", "HIGHS", "MILP", True),
        ("cvxpy", "HIGHS", "QP", False),
        ("cvxpy", "GUROBI", "NLP", False),
        ("matrix_bess", "IPOPT", "QP", None),  # not a CVXPY solver: unknown
        ("pyomo", "made_up", "LP", None),
    ],
)
def test_solver_supports(wrapper, solver, problem, expected):
    assert solver_supports(wrapper, solver, problem) is expected


@pytest.mark.parametrize("wrapper", ["pyomo", "cvxpy", "matrix_bess"])
def test_listed_objectives_resolve_in_their_wrapper(wrapper):
    """Guards the hand-written objective table against the wrappers' own maps."""
    from distopf.api import _resolve_wrapper

    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    wrapper_cls, _ = _resolve_wrapper(wrapper, None)
    instance = wrapper_cls(case)
    for objective in WRAPPER_OBJECTIVES[wrapper]:
        assert instance._resolve_objective(objective) is not None, objective


def test_listed_matrix_objectives_are_known():
    from distopf.wrappers import matrix_wrapper

    source = open(matrix_wrapper.__file__, encoding="utf-8").read()
    for objective in WRAPPER_OBJECTIVES["matrix"]:
        assert f'"{objective}": cp_obj' in source, objective


def test_parse_target():
    assert parse_target("loss_min", "") is None
    assert parse_target("target_p_total", " 1.2 ") == 1.2
    assert parse_target("target_q_3ph", "0.1, 0.2; 0.3") == [0.1, 0.2, 0.3]
    with pytest.raises(ValueError, match="three numbers"):
        parse_target("target_p_3ph", "1.0")
    with pytest.raises(ValueError, match="needs a target"):
        parse_target("target_p_total", None)
    assert set(TARGET_SIZES) <= set(WRAPPER_OBJECTIVES["matrix"])
