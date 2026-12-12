"""Which objectives and solvers each OPF configuration supports.

``WRAPPER_OBJECTIVES`` lists the objectives each wrapper accepts. ``problem_class`` names the optimization problem a run produces (``"LP"``,
``"QP"``, ``"SOCP"``, ``"SDP"``, ``"NLP"``, with an ``"MI"`` prefix when it has
integer variables), and ``solver_supports`` checks a solver against it. The
tables are conservative summaries of each solver's documented problem classes;
solvers that are not listed are treated as unknown rather than unsupported.
"""

from __future__ import annotations

from typing import Iterable, Optional

# Objectives each wrapper accepts: name -> (label, linear in the variables?).
# Aliases (e.g. "loss", "substation") are left out. The matrix wrapper's
# "gen_max"/"load_min" are left out too: they currently fail to solve.
_PROVIDER_OBJECTIVES = {
    "loss_min": ("Minimize losses", False),
    "loss_pq": ("Minimize losses (P²+Q² form)", False),
    "loss_i2r": ("Minimize losses (I²R form)", False),
    "curtail_min": ("Minimize curtailment", True),
    "substation_power": ("Minimize substation power", True),
    "voltage_min": ("Minimize voltage (CVR)", True),
    "voltage_deviation": ("Minimize voltage deviation", False),
    "cost_min": ("Minimize energy cost", True),
    "gen_cost_substation_penalty": ("Generation cost + substation penalty", False),
}
_TARGET_OBJECTIVES = {
    "target_p_total": ("Track total P target", False),
    "target_q_total": ("Track total Q target", False),
    "target_p_3ph": ("Track per-phase P target", False),
    "target_q_3ph": ("Track per-phase Q target", False),
}
WRAPPER_OBJECTIVES: dict[str, dict[str, tuple[str, bool]]] = {
    "pyomo": _PROVIDER_OBJECTIVES,
    "cvxpy": _PROVIDER_OBJECTIVES,
    "matrix": {
        "loss_min": ("Minimize losses", False),
        "curtail_min": ("Minimize curtailment", False),
        **_TARGET_OBJECTIVES,
    },
    "matrix_bess": {
        "loss_min": ("Minimize losses", False),
        "loss_batt": ("Minimize losses incl. battery", False),
        "curtail_min": ("Minimize curtailment", False),
        **_TARGET_OBJECTIVES,
        "none": ("None (feasibility only)", True),
    },
}
# Target objectives need run_opf(target=...): one value, or one per phase.
TARGET_SIZES = {
    "target_p_total": 1,
    "target_q_total": 1,
    "target_p_3ph": 3,
    "target_q_3ph": 3,
}

# Formulations whose constraints are not linear.
_FORMULATION_KIND = {"branchflow": "NLP", "socp": "SOCP", "sdp": "SDP"}

_ALL_MI = {"MILP", "MIQP", "MISOCP", "MINLP"}

# Pyomo solver names (``run_opf(wrapper="pyomo", solver=...)``).
PYOMO_SOLVER_SUPPORT: dict[str, set[str]] = {
    "ipopt": {"LP", "QP", "SOCP", "NLP"},
    "bonmin": {"LP", "QP", "SOCP", "NLP", *_ALL_MI},
    "couenne": {"LP", "QP", "SOCP", "NLP", *_ALL_MI},
    "mindtpy": _ALL_MI,
    # distopf enables NonConvex/FuncNonlinear for Gurobi under Pyomo.
    "gurobi": {"LP", "QP", "SOCP", "NLP", *_ALL_MI},
    "appsi_highs": {"LP", "MILP"},
    "highs": {"LP", "MILP"},
    "scip": {"LP", "QP", "SOCP", "NLP", *_ALL_MI},
    "glpk": {"LP", "MILP"},
    "cbc": {"LP", "MILP"},
}

# CVXPY solver names (matrix, matrix_bess and cvxpy wrappers). CVXPY only
# handles convex problems, so none of these accept NLP.
CVXPY_SOLVER_SUPPORT: dict[str, set[str]] = {
    "CLARABEL": {"LP", "QP", "SOCP", "SDP"},
    "SCS": {"LP", "QP", "SOCP", "SDP"},
    "ECOS": {"LP", "QP", "SOCP"},
    "OSQP": {"LP", "QP"},
    "PIQP": {"LP", "QP"},
    "PROXQP": {"LP", "QP"},
    "HIGHS": {"LP", "MILP"},
    "SCIPY": {"LP", "MILP"},
    "GLPK": {"LP"},
    "GLPK_MI": {"LP", "MILP"},
    "CBC": {"LP", "MILP"},
    "ECOS_BB": {"LP", "QP", "SOCP", "MILP", "MIQP", "MISOCP"},
    "GUROBI": {"LP", "QP", "SOCP", "MILP", "MIQP", "MISOCP"},
    "SCIP": {"LP", "QP", "SOCP", "MILP", "MIQP", "MISOCP"},
    "CPLEX": {"LP", "QP", "SOCP", "MILP", "MIQP", "MISOCP"},
    "XPRESS": {"LP", "QP", "SOCP", "MILP", "MIQP", "MISOCP"},
    "COPT": {"LP", "QP", "SOCP", "SDP", "MILP", "MIQP", "MISOCP"},
    "MOSEK": {"LP", "QP", "SOCP", "SDP", "MILP", "MIQP", "MISOCP"},
}


# Display names for solvers, including the power flow solvers.
SOLVER_NAMES = {
    "ipopt": "IPOPT",
    "mindtpy": "MindtPy",
    "appsi_highs": "HiGHS (APPSI)",
    "highs": "HiGHS",
    "gurobi": "Gurobi",
    "scip": "SCIP",
    "glpk": "GLPK",
    "cbc": "CBC",
    "bonmin": "Bonmin",
    "couenne": "Couenne",
    "clarabel": "Clarabel",
    "scs": "SCS",
    "scipy": "SciPy",
    "osqp": "OSQP",
    "fbs": "FBS",
    "opendss": "OpenDSS",
}


def solver_name(name: str) -> str:
    """Proper name of a solver, e.g. ``ipopt`` -> ``IPOPT``; unknown names are kept."""
    return SOLVER_NAMES.get(name.lower(), name)


# Objectives written in the squared branch current ``l``, which only the
# BranchFlow family of formulations has (LinDistFlow has no current variable).
CURRENT_OBJECTIVES = ("loss_i2r",)


def formulation_objectives(
    wrapper: str, formulation: Optional[str]
) -> dict[str, tuple[str, bool]]:
    """``WRAPPER_OBJECTIVES[wrapper]`` without the objectives ``formulation``
    cannot express; None means ``"lindist"``."""
    objectives = WRAPPER_OBJECTIVES[wrapper]
    if (formulation or "lindist") in _FORMULATION_KIND:
        return objectives
    return {k: v for k, v in objectives.items() if k not in CURRENT_OBJECTIVES}


def problem_class(
    formulation: Optional[str],
    objective: Optional[str],
    mi_controls: Iterable[str] = (),
    wrapper: str = "pyomo",
) -> str:
    """Problem class of an OPF run, e.g. ``"QP"`` or ``"MILP"``.

    Parameters
    ----------
    formulation : str or None
        ``run_opf`` formulation name; None means ``"lindist"``.
    objective : str or None
        Objective name. Whether it is linear depends on the wrapper (see
        ``WRAPPER_OBJECTIVES``); unknown objectives count as quadratic.
    mi_controls : iterable of str
        Enabled discrete controls (capacitor switching, regulator taps).
    wrapper : str
        ``run_opf`` wrapper.
    """
    formulation = formulation or "lindist"
    kind = _FORMULATION_KIND.get(formulation)
    if kind is None:  # the lindist family: linear constraints
        _, linear = WRAPPER_OBJECTIVES.get(wrapper, {}).get(
            objective or "", ("", False)
        )
        kind = "LP" if linear else "QP"
    integer = "_mi" in formulation or any(True for _ in mi_controls)
    return f"MI{kind}" if integer else kind


def solver_supports(wrapper: str, solver: str, problem: str) -> Optional[bool]:
    """Whether ``solver`` can solve ``problem`` under ``wrapper``.

    Returns None when the solver is not in the tables (support unknown).
    """
    if wrapper == "pyomo":
        support = PYOMO_SOLVER_SUPPORT.get(solver.lower())
    else:
        support = CVXPY_SOLVER_SUPPORT.get(solver.upper())
    if support is None:
        return None
    return problem in support


def solvers_for(wrapper: str, problem: str) -> list[str]:
    """Solvers in the tables that can solve ``problem`` under ``wrapper``."""
    table = PYOMO_SOLVER_SUPPORT if wrapper == "pyomo" else CVXPY_SOLVER_SUPPORT
    return [name for name, support in table.items() if problem in support]


def parse_target(objective: str, text: Optional[str]) -> Optional[float | list[float]]:
    """``run_opf(target=...)`` value for a target objective, else None.

    ``text`` is one number for ``*_total`` objectives or three comma-separated
    numbers (phases a, b, c) for ``*_3ph`` objectives.
    """
    size = TARGET_SIZES.get(objective)
    if size is None:
        return None
    parts = [p for p in (text or "").replace(";", ",").split(",") if p.strip()]
    if len(parts) != size:
        expected = "one number" if size == 1 else "three numbers (a, b, c)"
        raise ValueError(f"{objective} needs a target: {expected}.")
    values = [float(p) for p in parts]
    return values[0] if size == 1 else values


__all__ = [
    "CVXPY_SOLVER_SUPPORT",
    "PYOMO_SOLVER_SUPPORT",
    "TARGET_SIZES",
    "WRAPPER_OBJECTIVES",
    "parse_target",
    "solvers_for",
    "SOLVER_NAMES",
    "formulation_objectives",
    "problem_class",
    "solver_name",
    "solver_supports",
]
