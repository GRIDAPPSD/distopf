# fmt: off
"""
DistOPF - Multi-phase unbalanced optimal power flow for distribution systems.

This package provides tools for optimal power flow analysis including:
- Matrix-based models (CVXPY/CLARABEL) for convex problems
- Pyomo models (IPOPT) for non-linear problems  
- Forward-backward sweep power flow solver
- OpenDSS and CIM importers

Quick Start:
    >>> import distopf as opf
    >>> case = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    >>> # Preferred: get a unified result object
    >>> result = case.run_pf()
    >>> print(result.voltages.head())
    >>> # OPF also returns a PowerFlowResult
    >>> result = case.run_opf("loss_min", gen_control="Q")  # OPF
    >>> print(result.summary())
    
For Pyomo (NLP) workflows:
    >>> model = case.to_pyomo_model()
    >>> from distopf.pyomo_models import add_constraints, solve
    >>> add_constraints(model)
    >>> results = solve(model)
"""

# =============================================================================
# Package-level logger (NullHandler by default; ``verbose=True`` on run_opf /
# run_fbs adds a StreamHandler for casual users)
# =============================================================================
import logging as _logging
from typing import TYPE_CHECKING

logger = _logging.getLogger("distopf")
logger.addHandler(_logging.NullHandler())

# =============================================================================
# Eager imports: only what needs pandas/numpy (no cvxpy, pyomo, plotly, scipy)
# =============================================================================
from distopf.cases import CASES_DIR
from distopf.api import Case, create_case, replay
from distopf.results import PowerFlowResult
from distopf.fbs import (
    replay_exact_power_flow,
    replay_exact_power_flow_from_opf_result,
    run_fbs_from_saved_results,
    run_fbs_with_opf_setpoints,
    fbs_solve,
    FBS,
)
from distopf.utils.results_comparison import compare_voltage_results, compare_voltage_tables
from distopf.utils.input_handlers import (
    get,
    handle_bus_input,
    handle_branch_input,
    handle_gen_input,
    handle_cap_input,
    handle_bat_input,
    handle_reg_input,
    handle_schedules_input,
)

# bus_type options
SWING_FREE = "IN"
PQ_FREE = "OUT"
SWING_BUS = "SWING"
PQ_BUS = "PQ"
# generator mode options
CONSTANT_PQ = ""
CONSTANT_P = "Q"
CONSTANT_Q = "P"
CONTROL_PQ = "PQ"

# =============================================================================
# Lazy imports (heavy dependencies loaded on first attribute access)
#
# Importing cvxpy, pyomo, plotly and scipy takes many seconds, so ``import
# distopf`` (and the ``distopf`` CLI) must not pay for them. Names listed here
# are imported when first accessed, e.g. ``opf.plot_voltages`` or
# ``opf.pyomo_models``. A test (tests/test_import_time.py) guards this.
# =============================================================================
_LAZY_SUBMODULES = ("pyomo_models", "cvxpy_models", "matrix_models", "plot", "report")

_LAZY_ATTRIBUTES = {
    "DSSToCSVConverter": "distopf.dss_importer.dss_to_csv_converter",
    "LinDistModelL": "distopf.matrix_models.lindist_loads",
    "LinDistModelCapMI": "distopf.matrix_models.lindist_capacitor_mi",
    "LinDistModelCapacitorRegulatorMI": "distopf.matrix_models.lindist_capacitor_regulator_mi",
    "LinDistModel": "distopf.matrix_models.lindist",
    "cvxpy_mi_solve": "distopf.matrix_models.solvers",
    "cvxpy_solve": "distopf.matrix_models.solvers",
    "lp_solve": "distopf.matrix_models.solvers",
    "gradient_load_min": "distopf.matrix_models.objectives",
    "gradient_curtail": "distopf.matrix_models.objectives",
    "cp_obj_loss": "distopf.matrix_models.objectives",
    "cp_obj_target_p_3ph": "distopf.matrix_models.objectives",
    "cp_obj_target_p_total": "distopf.matrix_models.objectives",
    "cp_obj_target_q_3ph": "distopf.matrix_models.objectives",
    "cp_obj_target_q_total": "distopf.matrix_models.objectives",
    "cp_obj_curtail": "distopf.matrix_models.objectives",
    "cp_obj_curtail_lp": "distopf.matrix_models.objectives",
    "cp_obj_none": "distopf.matrix_models.objectives",
    "plot_network": "distopf.plot",
    "plot_voltages": "distopf.plot",
    "plot_power_flows": "distopf.plot",
    "plot_ders": "distopf.plot",
    "compare_flows": "distopf.plot",
    "compare_voltages": "distopf.plot",
    "voltage_differences": "distopf.plot",
    "plot_polar": "distopf.plot",
    "plot_gens": "distopf.plot",
    "plot_pq": "distopf.plot",
    "plot_batteries": "distopf.plot",
    "plot_system_timeseries": "distopf.plot",
    "plot_bus_timeseries": "distopf.plot",
    "write_report": "distopf.report",
    "create_model": "distopf.wrappers.matrix_wrapper",
    "auto_solve": "distopf.wrappers.matrix_wrapper",
}


def __getattr__(name: str):
    """Import heavy modules and names on first access, then cache them."""
    import importlib

    if name in _LAZY_SUBMODULES:
        value = importlib.import_module(f"distopf.{name}")
    elif name in _LAZY_ATTRIBUTES:
        value = getattr(importlib.import_module(_LAZY_ATTRIBUTES[name]), name)
    else:
        raise AttributeError(f"module 'distopf' has no attribute {name!r}")
    globals()[name] = value
    return value


if TYPE_CHECKING:  # let type checkers and IDEs see the lazy names
    from distopf.dss_importer.dss_to_csv_converter import DSSToCSVConverter
    from distopf.matrix_models.lindist import LinDistModel
    from distopf.matrix_models.lindist_capacitor_mi import LinDistModelCapMI
    from distopf.matrix_models.lindist_capacitor_regulator_mi import (
        LinDistModelCapacitorRegulatorMI,
    )
    from distopf.matrix_models.lindist_loads import LinDistModelL
    from distopf.matrix_models.objectives import (
        cp_obj_curtail,
        cp_obj_curtail_lp,
        cp_obj_loss,
        cp_obj_none,
        cp_obj_target_p_3ph,
        cp_obj_target_p_total,
        cp_obj_target_q_3ph,
        cp_obj_target_q_total,
        gradient_curtail,
        gradient_load_min,
    )
    from distopf.matrix_models.solvers import cvxpy_mi_solve, cvxpy_solve, lp_solve
    from distopf.plot import (
        compare_flows,
        compare_voltages,
        plot_batteries,
        plot_bus_timeseries,
        plot_ders,
        plot_gens,
        plot_network,
        plot_pq,
        plot_polar,
        plot_power_flows,
        plot_system_timeseries,
        plot_voltages,
        voltage_differences,
    )
    from distopf.report import write_report
    from distopf.wrappers.matrix_wrapper import auto_solve, create_model

# fmt: on


__all__ = [
    # Data containers
    "Case",
    "create_case",
    "replay",
    # Result containers
    "PowerFlowResult",
    "replay_exact_power_flow",
    "replay_exact_power_flow_from_opf_result",
    "run_fbs_from_saved_results",
    "run_fbs_with_opf_setpoints",
    # Power flow solver
    "fbs_solve",
    "FBS",
    # Matrix model classes
    "DSSToCSVConverter",
    "LinDistModelL",
    "LinDistModelCapMI",
    "LinDistModelCapacitorRegulatorMI",
    "LinDistModel",
    "cvxpy_mi_solve",
    "cvxpy_solve",
    "lp_solve",
    "gradient_load_min",
    "gradient_curtail",
    "cp_obj_loss",
    "cp_obj_target_p_3ph",
    "cp_obj_target_p_total",
    "cp_obj_target_q_3ph",
    "cp_obj_target_q_total",
    "cp_obj_curtail",
    "cp_obj_curtail_lp",
    "cp_obj_none",
    "compare_voltage_results",
    "compare_voltage_tables",
    "plot_network",
    "plot_voltages",
    "plot_power_flows",
    "plot_ders",
    "compare_flows",
    "compare_voltages",
    "voltage_differences",
    "plot_polar",
    "plot_gens",
    "plot_pq",
    "plot_batteries",
    "plot_system_timeseries",
    "plot_bus_timeseries",
    "write_report",
    "CASES_DIR",
    "create_model",
    "auto_solve",
    "get",
    "handle_bat_input",
    "handle_branch_input",
    "handle_bus_input",
    "handle_cap_input",
    "handle_gen_input",
    "handle_schedules_input",
    "handle_reg_input",
    "SWING_FREE",
    "PQ_FREE",
    "SWING_BUS",
    "PQ_BUS",
    "CONSTANT_PQ",
    "CONSTANT_P",
    "CONSTANT_Q",
    "CONTROL_PQ",
]
