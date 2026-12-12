from pathlib import Path
import copy
import functools
import logging
import warnings
import pandas as pd
from typing import Any, Optional, TYPE_CHECKING
from collections.abc import Callable
from distopf.results import SOURCE_BUS_TYPES
from distopf.utils.call_recorder import record_call

logger = logging.getLogger("distopf")

# Lazy imports for heavy dependencies (CIM/DSS converters, models)
# These are only imported when actually needed to improve startup time
if TYPE_CHECKING:
    from distopf.matrix_models.base import LinDistBase
    from distopf.results import PowerFlowResult

from distopf.utils.input_handlers import (
    handle_branch_input,
    handle_bus_input,
    handle_gen_input,
    handle_cap_input,
    handle_reg_input,
    handle_bat_input,
    handle_schedules_input,
)


# =============================================================================
# Device control modes
# =============================================================================

CONTROL_MODES = ("", "P", "Q", "PQ")

_CONTROL_VARIABLE_DEPRECATION = (
    "control_variable is deprecated. It sets the control mode of generators "
    "only (batteries keep bat_data.control_variable) and permanently changes "
    "case.gen_data. Use run_opf(gen_control=..., bat_control=...) to set modes "
    "for one run, or case.modify(gen_control=..., bat_control=...) to change "
    "the case."
)


_BOTH_CONTROLS_ERROR = "Pass gen_control or the deprecated control_variable, not both."


def _control_mode(value: str, name: str) -> str:
    """Return ``value`` as one of CONTROL_MODES (case-insensitive) or raise."""
    mode = value.strip().upper()
    if mode not in CONTROL_MODES:
        raise ValueError(f"{name} must be one of '', 'P', 'Q', 'PQ'; got {value!r}")
    return mode


def _with_control_column(data: pd.DataFrame, value: str, name: str) -> pd.DataFrame:
    """Return a copy of a device table with every row set to control mode ``value``."""
    mode = _control_mode(value, name)
    data = data.copy()
    data["control_variable"] = mode
    return data


# =============================================================================
# Wrapper registry — simple dict replaces BackendSelector class
# =============================================================================

# Lazy-populated on first use to avoid circular/heavy imports at module load
_WRAPPER_REGISTRY: dict | None = None


def _get_wrapper_registry() -> dict:
    """Lazy-load wrapper registry on first use."""
    global _WRAPPER_REGISTRY
    if _WRAPPER_REGISTRY is None:
        from distopf.wrappers import (
            MatrixWrapper,
            MatrixBessWrapper,
            PyomoWrapper,
            CvxpyWrapper,
        )

        _WRAPPER_REGISTRY = {
            "matrix": MatrixWrapper,
            "matrix_bess": MatrixBessWrapper,
            "pyomo": PyomoWrapper,
            "cvxpy": CvxpyWrapper,
        }
    return _WRAPPER_REGISTRY


# Maps formulation name → (default_wrapper, model_type, compatible_wrappers)
# This is the public API for selecting a specific math formulation.
_FORMULATION_REGISTRY: dict[str, dict] = {
    # Pyomo BranchFlow (nonlinear, IPOPT/MINLP)
    "branchflow": {
        "default_wrapper": "pyomo",
        "model_type": "branchflow",
        "compatible_wrappers": ["pyomo", "cvxpy"],
    },
    # Pyomo SOCP relaxation of BranchFlow (NLP/IPOPT path)
    "socp": {
        "default_wrapper": "pyomo",
        "model_type": "socp",
        "compatible_wrappers": ["pyomo", "cvxpy"],
    },
    # CVXPY SDP relaxation of BranchFlow
    "sdp": {
        "default_wrapper": "cvxpy",
        "model_type": "sdp",
        "compatible_wrappers": ["cvxpy"],
    },
    # LinDistFlow — supported by both pyomo (default) and matrix
    "lindist": {
        "default_wrapper": "pyomo",
        "model_type": "lindist",
        "compatible_wrappers": ["pyomo", "matrix", "cvxpy"],
    },
    # Matrix single-step formulations
    "lindist_cap_mi": {
        "default_wrapper": "matrix",
        "model_type": "lindist_cap_mi",
        "compatible_wrappers": ["matrix"],
    },
    "lindist_reg_mi": {
        "default_wrapper": "matrix",
        "model_type": "lindist_reg_mi",
        "compatible_wrappers": ["matrix"],
    },
    "lindist_cap_reg_mi": {
        "default_wrapper": "matrix",
        "model_type": "lindist_cap_reg_mi",
        "compatible_wrappers": ["matrix"],
    },
    "lindist_loads": {
        "default_wrapper": "matrix",
        "model_type": "lindist_loads",
        "compatible_wrappers": ["matrix"],
    },
    # Multi-period BESS formulations (matrix_bess only)
    "lindist_mp": {
        "default_wrapper": "matrix_bess",
        "model_type": "lindist_mp",
        "compatible_wrappers": ["matrix_bess"],
    },
    "lindist_mpl": {
        "default_wrapper": "matrix_bess",
        "model_type": "lindist_mpl",
        "compatible_wrappers": ["matrix_bess"],
    },
    "lindist_cap_mi_mp": {
        "default_wrapper": "matrix_bess",
        "model_type": "lindist_cap_mi_mp",
        "compatible_wrappers": ["matrix_bess"],
    },
}


def _resolve_wrapper(wrapper: Optional[str], formulation: Optional[str]) -> tuple:
    """Resolve wrapper + formulation to (wrapper_class, extra_kwargs).

    Parameters
    ----------
    wrapper : str or None
        Wrapper name: "pyomo", "cvxpy", "matrix", or "matrix_bess". If None, the wrapper
        is auto-selected from the formulation (or defaults to "pyomo").
    formulation : str or None
        Formulation name (e.g., "lindist", "branchflow", "lindist_cap_mi").
        When provided, injects the appropriate ``model_type`` kwarg for the
        selected wrapper and auto-selects the default wrapper if ``wrapper``
        is None.

    Returns
    -------
    tuple
        (wrapper_class, extra_kwargs) where extra_kwargs is merged into the
        kwargs forwarded to ``wrapper.solve()``.

    Raises
    ------
    ValueError
        If wrapper or formulation name is not recognized, or if the wrapper
        and formulation are incompatible.
    """
    registry = _get_wrapper_registry()

    # Neither specified → default to pyomo with no extra kwargs
    if wrapper is None and formulation is None:
        return registry["pyomo"], {}

    # Validate wrapper name if provided
    if wrapper is not None:
        wrapper = wrapper.lower().strip()
        if wrapper not in registry:
            supported = sorted(registry)
            raise ValueError(
                f"Unknown wrapper: '{wrapper}'. Supported: {', '.join(supported)}"
            )

    # Validate formulation name if provided
    extra_kwargs: dict = {}
    if formulation is not None:
        formulation = formulation.lower().strip()
        if formulation not in _FORMULATION_REGISTRY:
            supported = sorted(_FORMULATION_REGISTRY)
            raise ValueError(
                f"Unknown formulation: '{formulation}'. "
                f"Supported: {', '.join(supported)}"
            )
        form_info = _FORMULATION_REGISTRY[formulation]
        extra_kwargs["model_type"] = form_info["model_type"]
        if wrapper is None:
            # Auto-select the default wrapper for this formulation
            wrapper = form_info["default_wrapper"]
        elif wrapper not in form_info["compatible_wrappers"]:
            compatible = ", ".join(f"'{w}'" for w in form_info["compatible_wrappers"])
            raise ValueError(
                f"Formulation '{formulation}' is not compatible with "
                f"wrapper '{wrapper}'. "
                f"Compatible wrappers: {compatible}"
            )

    return registry[wrapper], extra_kwargs


_PYOMO_SOLVER_CANDIDATES = (
    "ipopt",
    "bonmin",
    "couenne",
    "mindtpy",
    "gurobi",
    "appsi_highs",
    "highs",
    "scip",
    "glpk",
    "cbc",
)


@functools.cache
def available_solvers(wrapper: str) -> list[str]:
    """Solver names usable as ``run_opf(wrapper=wrapper, solver=...)`` here.

    ``"pyomo"`` lists the known Pyomo solvers that are installed; the matrix,
    matrix_bess and cvxpy wrappers accept any installed CVXPY solver. The
    result is cached because checking Pyomo solvers takes about a second.
    """
    if wrapper == "pyomo":
        import pyomo.environ as pyo

        return [
            name
            for name in _PYOMO_SOLVER_CANDIDATES
            if pyo.SolverFactory(name).available(exception_flag=False)
        ]
    if wrapper in ("matrix", "matrix_bess", "cvxpy"):
        import cvxpy as cp

        return list(cp.installed_solvers())
    raise ValueError(f"Unknown wrapper: {wrapper!r}")


def _check_solver_supports(
    wrapper: Optional[str],
    formulation: Optional[str],
    objective: Any,
    control_capacitors: bool,
    control_regulators: bool,
    solver: Optional[str],
) -> None:
    """Fail fast when ``solver`` cannot solve the problem this run would build.

    Skipped without an explicit solver, for callable objectives (their form is
    unknown) and for solvers missing from ``distopf.solver_support``.
    """
    if not solver or not isinstance(objective, str):
        return
    from distopf.solver_support import problem_class, solver_supports, solvers_for

    if wrapper:
        wrapper_name = wrapper.lower().strip()
    elif formulation in _FORMULATION_REGISTRY:
        wrapper_name = _FORMULATION_REGISTRY[formulation]["default_wrapper"]
    else:
        wrapper_name = "pyomo"
    mi_controls = [
        name
        for name, enabled in (
            ("capacitors", control_capacitors),
            ("regulators", control_regulators),
        )
        if enabled
    ]
    problem = problem_class(formulation, objective, mi_controls, wrapper_name)
    if solver_supports(wrapper_name, solver, problem) is False:
        able = ", ".join(solvers_for(wrapper_name, problem)) or "none known"
        raise ValueError(
            f"Solver {solver!r} cannot solve this {problem} problem "
            f"({formulation or 'lindist'} formulation, {objective} objective, "
            f"{wrapper_name} wrapper). Solvers that can: {able}."
        )


def formulation_wrappers() -> dict[str, list[str]]:
    """Map each formulation name to its compatible wrappers, default first.

    Examples
    --------
    >>> formulation_wrappers()["lindist"]
    ['pyomo', 'matrix', 'cvxpy']
    """
    options = {}
    for name, info in _FORMULATION_REGISTRY.items():
        default = info["default_wrapper"]
        others = [w for w in info["compatible_wrappers"] if w != default]
        options[name] = [default, *others]
    return options


class Case:
    """
    Primary data container and workflow class for DistOPF.

    This class holds all power system data (branches, buses, generators, capacitors,
    regulators, batteries, and time-series schedules) and provides convenience methods
    for running power flow and optimal power flow analyses.

    Parameters
    ----------
    branch_data : pd.DataFrame
        DataFrame containing branch data (r and x values, limits)
    bus_data : pd.DataFrame
        DataFrame containing bus data (loads, voltages, limits)
    gen_data : pd.DataFrame, optional
        DataFrame containing generator/DER data
    cap_data : pd.DataFrame, optional
        DataFrame containing capacitor data
    reg_data : pd.DataFrame, optional
        DataFrame containing regulator data
    bat_data : pd.DataFrame, optional
        DataFrame containing battery storage data
    schedules : pd.DataFrame, optional
        DataFrame containing time-series schedules for loads/generation
    start_step : int, default 0
        Starting time step for multi-period analysis
    n_steps : int, default 1
        Number of time steps for multi-period analysis
    delta_t : float, default 1.0
        Hours per time step
    ignore_schedule : bool, default False
        If True, ignore all schedule data and use multiplier=1.0 for all loads
        and generators at every time step.  Useful for single-step analyses
        where schedule effects are unwanted.
    ignore_gen : bool, default False
        If True, replace gen_data with an empty DataFrame (no generators).
    ignore_bat : bool, default False
        If True, replace bat_data with an empty DataFrame (no batteries).
    ignore_cap : bool, default False
        If True, replace cap_data with an empty DataFrame (no capacitors).
    ignore_reg : bool, default False
        If True, replace reg_data with an empty DataFrame (no regulators).

    Examples
    --------
    >>> from distopf import Case, create_case, CASES_DIR
    >>> case = create_case(CASES_DIR / "csv" / "ieee13")
    >>> result = case.run_pf()
    >>> print(result.voltages.head())
    """

    def __init__(
        self,
        branch_data: pd.DataFrame,
        bus_data: pd.DataFrame,
        gen_data: Optional[pd.DataFrame] = None,
        cap_data: Optional[pd.DataFrame] = None,
        reg_data: Optional[pd.DataFrame] = None,
        bat_data: Optional[pd.DataFrame] = None,
        schedules: Optional[pd.DataFrame] = None,
        start_step: int = 0,
        n_steps: int = 1,
        delta_t: float = 1,  # hours per step
        ignore_schedule: bool = False,
        ignore_gen: bool = False,
        ignore_bat: bool = False,
        ignore_cap: bool = False,
        ignore_reg: bool = False,
    ):
        self.branch_data = handle_branch_input(branch_data)
        self.bus_data = handle_bus_input(bus_data)
        self.ignore_gen = ignore_gen
        self.ignore_bat = ignore_bat
        self.ignore_cap = ignore_cap
        self.ignore_reg = ignore_reg
        if ignore_gen:
            self.gen_data = handle_gen_input(None)
            logger.info("ignore_gen=True: generators removed")
        else:
            self.gen_data = handle_gen_input(gen_data)
        if ignore_cap:
            self.cap_data = handle_cap_input(None)
            logger.info("ignore_cap=True: capacitors removed")
        else:
            self.cap_data = handle_cap_input(cap_data)
        if ignore_reg:
            self.reg_data = handle_reg_input(None)
            logger.info("ignore_reg=True: regulators removed")
        else:
            self.reg_data = handle_reg_input(reg_data)
        if ignore_bat:
            self.bat_data = handle_bat_input(None)
            logger.info("ignore_bat=True: batteries removed")
        else:
            self.bat_data = handle_bat_input(bat_data)
        self.ignore_schedule = ignore_schedule
        if ignore_schedule:
            self.schedules = handle_schedules_input(None)
            logger.info("ignore_schedule=True: all schedule multipliers set to 1.0")
        else:
            self.schedules = handle_schedules_input(schedules)
        self.start_step = start_step
        self.n_steps = n_steps
        self.delta_t = delta_t  # hours per step

        # Replay provenance and scenario modifications. The saved input snapshot
        # contains the already-modified data; these fields describe how it was
        # produced without changing replay behavior for that snapshot.
        self._source_path: Optional[str] = None
        self._modifications: dict = {}

        # Result storage (populated after running analysis)
        self._model: Optional["LinDistBase"] = None
        self._result = None

        self._validate_case()

    @staticmethod
    def _enable_verbose():
        """Add a stderr StreamHandler to the distopf logger at INFO level.

        Returns the handler so the caller can remove it after the solve.
        """
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("%(name)s | %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        return handler

    @staticmethod
    def _disable_verbose(handler):
        """Remove a previously-added verbose handler."""
        logger.removeHandler(handler)

    def _log_schedule_summary(self):
        """Emit an INFO log summarising active schedule multipliers."""
        if self.schedules is None or self.schedules.empty:
            logger.info("Schedules: none (all multipliers = 1.0)")
            return
        cols = [c for c in self.schedules.columns if c != "time"]
        steps = range(self.start_step, self.start_step + self.n_steps)
        lines = [
            f"Schedules: {len(cols)} column(s) {cols}, "
            f"time steps {self.start_step}..{self.start_step + self.n_steps - 1}"
        ]
        for c in cols:
            vals = [self.schedules.at[t, c] for t in steps if t in self.schedules.index]
            if vals:
                lines.append(f"  {c}: min={min(vals):.4g}, max={max(vals):.4g}")
        logger.info("\n".join(lines))

    def _validate_case(self):
        """
        Validate case data for consistency and correctness.

        Raises
        ------
        ValueError
            If critical validation errors are found (swing bus, connectivity,
            control variables, non-negative ratings)

        Warns
        -----
        UserWarning
            For non-critical issues that may indicate problems (voltage limits,
            phase consistency)
        """
        from distopf.validators import CaseValidator

        # Use centralized validator
        validator = CaseValidator(self)
        is_valid, errors, warnings_list = validator.validate_all()

        # Issue warnings
        for warning_msg in warnings_list:
            warnings.warn(warning_msg, UserWarning, stacklevel=3)

        # Raise if any critical errors
        if not is_valid:
            raise ValueError(
                "Case validation failed with the following errors:\n  - "
                + "\n  - ".join(errors)
            )

    @property
    def model(self) -> Optional["LinDistBase"]:
        """The optimization model from last analysis (None if not yet run)."""
        return self._model

    def _with_case_name(self, result):
        """Fill ``result.case_name`` from this case's name when it is unset."""
        if getattr(result, "case_name", "unset") is None:
            result.case_name = self.name
        return result

    @property
    def name(self) -> Optional[str]:
        """Name of the folder or file the case was loaded from (None if built in memory)."""
        if self._source_path is None:
            return None
        return Path(self._source_path).name

    # -------------------------------------------------------------------------
    # Analysis Methods
    # -------------------------------------------------------------------------
    @record_call
    def run_pf(
        self,
        raw_result: bool = False,
        *,
        solver: str = "fbs",
        opf_result: Optional["PowerFlowResult"] = None,
    ):
        """
        Run unconstrained power flow analysis.

        This runs power flow without any optimization constraints (wide voltage
        limits, no control variables). Use this to check the base case before
        optimization, or to check an OPF result with an exact power flow.

        Parameters
        ----------
        raw_result : bool, default False
            Unused; kept for backward compatibility.
        solver : {"fbs", "opendss"}, default "fbs"
            Power flow solver. ``"opendss"`` writes the case with
            :func:`distopf.dss_importer.csv_to_dss_converter.case_to_dss` and solves
            it in OpenDSS (needs ``opendssdirect``); it returns the full result read from the solved
            circuit (voltages, angles, branch flows and currents, device power, taps).
        opf_result : PowerFlowResult, optional
            OPF result whose generator, battery, MPSSD, OUT-bus load, regulator
            and capacitor decisions replace the case values (see
            :func:`distopf.fbs.run_fbs_with_opf_setpoints`). MPSSD setpoints are
            read from ``opf_result.raw_result`` when not on the result.

        Returns
        -------
        PowerFlowResult
            With ``opf_result`` given, the result's ``opf_result`` attribute
            keeps it (solve time, status, tables), next to the power flow's own.

        Examples
        --------
        >>> case = create_case(CASES_DIR / "csv" / "ieee13")
        >>> result = case.run_pf()
        >>> dss_result = case.run_pf(solver="opendss")
        >>> print(result.voltages.head())
        """
        if solver == "fbs":
            from distopf.fbs import FBS, run_fbs_with_opf_setpoints

            if opf_result is not None:
                result = run_fbs_with_opf_setpoints(self, opf_result)
            else:
                result = FBS(self).solve(
                    max_iterations=100, tolerance=1e-6, verbose=False
                )
        elif solver == "opendss":
            from distopf.dss_importer.csv_to_dss_converter import run_opendss

            result = run_opendss(self, opf_result)
        else:
            raise ValueError(
                f"Unknown power flow solver {solver!r}; use 'fbs' or 'opendss'"
            )
        result.opf_result = opf_result  # keep the OPF's solver data and tables
        return self._with_case_name(result)

    @record_call
    def run_fbs(
        self,
        max_iterations: int = 100,
        tolerance: float = 1e-6,
        verbose: bool = False,
        initial_voltages: Optional[dict[int, Any]] = None,
        initial_currents: Optional[dict[int, Any]] = None,
    ):
        """
        Run Forward-Backward Sweep (FBS) power flow analysis.

        FBS is a traditional power flow solver specifically designed for
        3-phase unbalanced radial distribution networks. It's fast and
        robust for this class of problems.

        Parameters
        ----------
        max_iterations : int, default 100
            Maximum number of iterations for convergence
        tolerance : float, default 1e-6
            Convergence tolerance (voltage change in p.u.)
        verbose : bool, default False
            Print iteration information
        initial_voltages : dict, optional
            Initial voltage state, such as the previous time step's solution.
        initial_currents : dict, optional
            Initial branch-current state, used with ``initial_voltages``.

        Returns
        -------
        PowerFlowResult
            Result object with all power flow outputs:
            - voltages: Bus voltage magnitudes (p.u.)
            - voltage_angles: Bus voltage angles (degrees)
            - active_power_flows: Branch active power flows (p.u.)
            - reactive_power_flows: Branch reactive power flows (p.u.)
            - currents: Branch currents (p.u.)
            - current_angles: Branch current angles (degrees)

        Examples
        --------
        >>> case = create_case(CASES_DIR / "csv" / "ieee13")
        >>> result = case.run_fbs()
        >>> print(result.voltages.head())
        >>> print(result.currents.head())
        """
        from distopf.fbs import FBS

        handler = self._enable_verbose() if verbose else None
        try:
            logger.info(
                "Running FBS power flow (%d buses, %d branches)",
                len(self.bus_data),
                len(self.branch_data),
            )
            self._log_schedule_summary()
            fbs = FBS(self)
            result = fbs.solve(
                max_iterations=max_iterations,
                tolerance=tolerance,
                verbose=verbose,
                initial_voltages=initial_voltages,
                initial_currents=initial_currents,
            )
            logger.info("FBS completed")
            return result
        finally:
            if handler:
                self._disable_verbose(handler)

    @record_call
    def run_opf(
        self,
        objective: Optional[str | Callable] = None,
        control_variable: Optional[str] = None,
        control_regulators: bool = False,
        control_capacitors: bool = False,
        wrapper: Optional[str] = None,
        formulation: Optional[str] = None,
        raw_result: bool = False,
        duals: bool = False,
        verbose: bool = False,
        gen_control: Optional[str] = None,
        bat_control: Optional[str] = None,
        **kwargs,
    ):
        """
        Run optimal power flow analysis.

        Parameters
        ----------
        objective : str or Callable, optional
            Objective function for optimization. The names accepted depend on
            the wrapper; ``distopf.solver_support.WRAPPER_OBJECTIVES`` lists
            them with descriptions. Case-insensitive string options:

            - pyomo and cvxpy: "loss_min" (I^2*R when the model has a current
              variable, otherwise (P^2+Q^2)*r), "loss_pq", "loss_i2r",
              "curtail_min", "substation_power", "voltage_min" (CVR),
              "voltage_deviation", "cost_min", "gen_cost_substation_penalty"
            - matrix: "loss_min", "curtail_min", "target_p_total",
              "target_q_total", "target_p_3ph", "target_q_3ph" (target
              objectives need ``target=``: a number, or three per-phase values)
            - matrix_bess: as matrix, plus "loss_batt" and "none"
        control_variable : str, optional
            Deprecated; use ``gen_control``. Sets the control mode of every
            generator (not batteries) and permanently changes
            ``case.gen_data``.
        control_regulators : bool, default False
            Enable mixed-integer regulator tap optimization
        control_capacitors : bool, default False
            Enable mixed-integer capacitor switching optimization
        wrapper : str, optional
            Solver wrapper to use:
            - "matrix": CVXPY/CLARABEL (fast, convex problems only)
            - "matrix_bess": Multi-period matrix model (supports batteries, schedules)
            - "pyomo": Pyomo/IPOPT (NLP-capable, supports lindist, branchflow, and socp)
            - "cvxpy": Provider-based CVXPY mirror of the pyomo models (lindist,
              branchflow via DNLP/IPOPT, socp)
            - None: Auto-selected from ``formulation``, or defaults to "pyomo"
        formulation : str, optional
            Math formulation to use. Auto-selects the appropriate wrapper when
            ``wrapper`` is not specified. Options:
            - "lindist": Linear DistFlow (pyomo default; also in matrix)
            - "branchflow": Nonlinear BranchFlow (pyomo + IPOPT/MINLP)
            - "socp": SOCP relaxation of BranchFlow (pyomo + IPOPT/MINLP)
            - "lindist_cap_mi": LinDist + capacitor MILP (matrix)
            - "lindist_reg_mi": LinDist + regulator MILP (matrix)
            - "lindist_cap_reg_mi": LinDist + capacitor+regulator MILP (matrix)
            - "lindist_loads": LinDist loads variant (matrix)
            - "lindist_mp": Multi-period LinDist (matrix_bess)
            - "lindist_mpl": Multi-period LinDist loads (matrix_bess, default)
            - "lindist_cap_mi_mp": Multi-period + capacitor MILP (matrix_bess)
        raw_result : bool, default False
            If True, return raw result object instead of DataFrames
        duals : bool, default False
            If True (pyomo wrapper only), extract dual variables from constraints.
            Duals are stored directly on the result as dual_power_balance_p, etc.
        verbose : bool, default False
            If True, print diagnostic information about the solve: wrapper
            selection, schedule multiplier summaries, and timing.
        gen_control : {"", "P", "Q", "PQ"}, optional
            Control mode for every generator, for this run only (the case is
            not changed). None keeps each row's ``gen_data.control_variable``.
            "" fixes P and Q; "P" optimizes P up to the available ``p``
            (curtailment); "Q" optimizes Q; "PQ" optimizes both.
        bat_control : {"", "P", "Q", "PQ"}, optional
            Control mode for every battery, for this run only. None keeps each
            row's ``bat_data.control_variable`` (missing column means "P").
            "" fixes P and Q at ``bat_data.p``/``q``; "P" optimizes
            charge/discharge; "Q" optimizes Q; "PQ" optimizes both.
        **kwargs
            Additional arguments passed to solver (e.g., target, error_percent, solver)

        Returns
        -------
        PowerFlowResult
            Result object containing voltages, power flows, and generation data.
            If raw_result=True, returns the wrapper-specific raw result instead.

        """
        handler = self._enable_verbose() if verbose else None
        try:
            # Resolve objective alias at entry point (single point of resolution)
            if isinstance(objective, str):
                from distopf.wrappers.matrix_wrapper import resolve_objective_alias

                objective = resolve_objective_alias(objective)

            if control_variable is not None:
                warnings.warn(
                    _CONTROL_VARIABLE_DEPRECATION, DeprecationWarning, stacklevel=3
                )
                if gen_control is not None:
                    raise ValueError(_BOTH_CONTROLS_ERROR)

            logger.info(
                "Running OPF: objective=%s, gen_control=%s, bat_control=%s, "
                "wrapper=%s, formulation=%s, n_steps=%d, start_step=%d",
                objective,
                gen_control if control_variable is None else control_variable,
                bat_control,
                wrapper,
                formulation,
                self.n_steps,
                self.start_step,
            )
            self._log_schedule_summary()

            wrapper_cls, extra_kwargs = _resolve_wrapper(wrapper, formulation)
            _check_solver_supports(
                wrapper,
                formulation,
                objective,
                control_capacitors,
                control_regulators,
                kwargs.get("solver"),
            )
            kwargs.update(extra_kwargs)

            wrapper_obj = wrapper_cls(self._with_controls(gen_control, bat_control))

            # Deprecated behavior, kept as is: permanently changes self.gen_data.
            if control_variable is not None:
                wrapper_obj.set_control_variable(control_variable)

            result = wrapper_obj.solve(
                objective=objective,
                control_regulators=control_regulators,
                control_capacitors=control_capacitors,
                raw_result=raw_result,
                duals=duals,
                verbose=verbose,
                **kwargs,
            )

            logger.info(
                "OPF completed (wrapper=%s, formulation=%s)", wrapper, formulation
            )
            return self._with_case_name(result)
        finally:
            if handler:
                self._disable_verbose(handler)

    @record_call
    def run_enapp(
        self,
        area_info: dict[str, dict[str, list]],
        objective: Optional[str | Callable] = "loss_min",
        swing_voltage_slack_penalty: float = 1e6,
        damping_factor: float = 1.0,
        tol: float = 1e-6,
        max_iterations: int = 100,
        parallel: bool = True,
        solve_callback: Optional[Callable] = None,
        iteration_callback: Optional[Callable] = None,
        verbose_enapp: bool = False,
        **kwargs,
    ):
        """Run the spatial ENAPP solver with replayable call metadata.

        ``area_info`` must contain JSON-safe area topology records with
        ``up_buses``, ``up_areas``, and ``down_areas`` lists. Named objectives
        produce replayable runs; custom objectives or callbacks are retained for
        interactive use but are marked non-replayable by ``record_call``.
        """
        _validate_area_info(area_info)
        from distopf.distributed.spatial.enapp_agents import solve_enapp

        return solve_enapp(
            self,
            area_info=area_info,
            objective=objective,
            swing_voltage_slack_penalty=swing_voltage_slack_penalty,
            damping_factor=damping_factor,
            tol=tol,
            max_iterations=max_iterations,
            parallel=parallel,
            solve_callback=solve_callback,
            iteration_callback=iteration_callback,
            verbose_enapp=verbose_enapp,
            **kwargs,
        )

    @record_call
    def run_admm(
        self,
        area_info: dict[str, dict[str, list]],
        objective: Optional[str | Callable] = "loss_min",
        scaled: bool = True,
        rho_v_up: float = 1e6,
        rho_s_dn: float = 1e6,
        rho_v_dn: float = 1e6,
        rho_s_up: float = 1e6,
        tol: float = 1e-4,
        max_iterations: int = 200,
        parallel: bool = True,
        solve_callback: Optional[Callable] = None,
        iteration_callback: Optional[Callable] = None,
        verbose_admm: bool = False,
        **kwargs,
    ):
        """Run the spatial ADMM solver with replayable call metadata."""
        _validate_area_info(area_info)
        from distopf.distributed.spatial.admm_agents import solve_admm

        return solve_admm(
            self,
            area_info=area_info,
            objective=objective,
            scaled=scaled,
            rho_v_up=rho_v_up,
            rho_s_dn=rho_s_dn,
            rho_v_dn=rho_v_dn,
            rho_s_up=rho_s_up,
            tol=tol,
            max_iterations=max_iterations,
            parallel=parallel,
            solve_callback=solve_callback,
            iteration_callback=iteration_callback,
            verbose_admm=verbose_admm,
            **kwargs,
        )

    # -------------------------------------------------------------------------
    # Model Creation Methods (for advanced users)
    # -------------------------------------------------------------------------

    def to_matrix_model(
        self,
        control_variable: str = "",
        control_regulators: bool = False,
        control_capacitors: bool = False,
        multiperiod: Optional[bool] = None,
    ):
        """
        Create a matrix-based LinDistModel for direct manipulation.

        Use this when you need direct access to the optimization model for
        custom constraints or objectives.

        Parameters
        ----------
        control_variable : str, default ""
            Control variable: "", "P", "Q", or "PQ"
        control_regulators : bool, default False
            Enable regulator tap control (single-period only)
        control_capacitors : bool, default False
            Enable capacitor switching control (single-period only)
        multiperiod : bool, optional
            If True, create multi-period model (LinDistMPL).
            If False, create single-period model (LinDistModel).
            If None, auto-detect based on n_steps and bat_data.

        Returns
        -------
        LinDistBase or LinDistBaseMP
            The matrix optimization model

        Examples
        --------
        >>> # Single-period model
        >>> case = create_case(CASES_DIR / "csv" / "ieee13")
        >>> model = case.to_matrix_model(control_variable="Q")
        >>> from distopf.matrix_models.solvers import cvxpy_solve
        >>> result = cvxpy_solve(model, custom_objective)

        >>> # Multi-period model with batteries
        >>> case = create_case(CASES_DIR / "csv" / "ieee13_bat", n_steps=24)
        >>> model = case.to_matrix_model(multiperiod=True)
        >>> from distopf.matrix_models.matrix_bess import cvxpy_solve, cp_obj_loss
        >>> result = cvxpy_solve(model, cp_obj_loss)
        """
        # Auto-detect multiperiod
        if multiperiod is None:
            multiperiod = False

        if multiperiod:
            from distopf.matrix_models.matrix_bess import LinDistMPL

            # Update gen_data control variable if specified
            gen_data = self.gen_data
            if control_variable and gen_data is not None:
                gen_data = gen_data.copy()
                gen_data.control_variable = control_variable

            return LinDistMPL(
                branch_data=self.branch_data,
                bus_data=self.bus_data,
                gen_data=gen_data,
                cap_data=self.cap_data,
                reg_data=self.reg_data,
                bat_data=self.bat_data,
                schedules=self.schedules,
                start_step=self.start_step,
                n_steps=self.n_steps,
                delta_t=self.delta_t,
            )
        else:
            from distopf.wrappers.matrix_wrapper import create_model

            return create_model(
                control_variable=control_variable,
                control_regulators=control_regulators,
                control_capacitors=control_capacitors,
                branch_data=self.branch_data,
                bus_data=self.bus_data,
                gen_data=self.gen_data,
                cap_data=self.cap_data,
                reg_data=self.reg_data,
            )

    def to_pyomo_model(self, **kwargs):
        """
        Create a Pyomo model for non-linear optimization.

        Use this when you need NLP capabilities or custom non-linear constraints.

        Parameters
        ----------
        **kwargs
            Additional arguments passed to create_lindist_model

        Returns
        -------
        pyo.ConcreteModel
            Pyomo optimization model

        Examples
        --------
        >>> case = create_case(CASES_DIR / "csv" / "ieee13")
        >>> model = case.to_pyomo_model()
        >>> from distopf.pyomo_models import solve
        >>> results = solve(model)
        """
        from distopf.pyomo_models import create_lindist_model

        return create_lindist_model(self, **kwargs)

    def to_cvxpy_model(self, **kwargs):
        """
        Create a CVXPY model that mirrors :meth:`to_pyomo_model`.

        Parameters
        ----------
        **kwargs
            Additional arguments passed to
            ``cvxpy_models_performance.create_lindist_model``

        Returns
        -------
        distopf.cvxpy_models_performance.common.model.CvxModel
            CVXPY optimization model

        Examples
        --------
        >>> case = create_case(CASES_DIR / "csv" / "ieee13")
        >>> model = case.to_cvxpy_model()
        >>> from distopf.cvxpy_models_performance import (
        ...     solve, set_objective, loss_objective_rule
        ... )
        >>> set_objective(model, loss_objective_rule)
        >>> results = solve(model)
        """
        from distopf.cvxpy_models_performance import create_lindist_model

        return create_lindist_model(self, **kwargs)

    def plot_network(
        self,
        results=None,
        v_min: float = 0.95,
        v_max: float = 1.05,
        show_phases: str = "abc",
        show_reactive_power: bool = False,
    ):
        """Plot network visualization with or without results."""
        from distopf.plot import plot_network

        if results:
            return results.plot_network(
                v_min,
                v_max,
                show_phases,
                show_reactive_power,
            )
        return plot_network(
            self,
            v_min=v_min,
            v_max=v_max,
            show_phases=show_phases,
            show_reactive_power=show_reactive_power,
        )

    def plot_schedules(self):
        """Plot time-series schedules as faceted line plots.

        Each schedule column is plotted as a separate facet row with its own
        independent y-axis scale and colored line.

        Returns
        -------
        fig : Plotly figure object
            Faceted line plot with one row per schedule variable

        Raises
        ------
        RuntimeError
            If no schedules are available in the case
        """
        if self.schedules is None or self.schedules.empty:
            raise RuntimeError("No schedules available in this case.")
        from distopf.plot import plot_schedules

        return plot_schedules(self.schedules, delta_t=self.delta_t)

    # -------------------------------------------------------------------------
    # Case Modification Methods
    # -------------------------------------------------------------------------

    def modify(
        self,
        load_mult: Optional[float] = None,
        gen_mult: Optional[float] = None,
        control_variable: Optional[str] = None,
        v_swing: Optional[float] = None,
        v_min: Optional[float] = None,
        v_max: Optional[float] = None,
        cvr_p: Optional[float] = None,
        cvr_q: Optional[float] = None,
        gen_control: Optional[str] = None,
        bat_control: Optional[str] = None,
    ) -> "Case":
        """
        Modify case parameters in-place and return self for chaining.

        Parameters
        ----------
        load_mult : float, optional
            Multiply all loads by this factor
        gen_mult : float, optional
            Multiply all generator outputs and ratings by this factor
        control_variable : str, optional
            Deprecated; use ``gen_control``.
        v_swing : float, optional
            Set swing bus voltage (per-unit)
        v_min : float, optional
            Set minimum voltage limit for all buses (per-unit)
        v_max : float, optional
            Set maximum voltage limit for all buses (per-unit)
        cvr_p : float, optional
            Set CVR factor for active power loads
        cvr_q : float, optional
            Set CVR factor for reactive power loads
        gen_control : {"", "P", "Q", "PQ"}, optional
            Set ``gen_data.control_variable`` for every generator. See
            ``run_opf`` for what each mode does.
        bat_control : {"", "P", "Q", "PQ"}, optional
            Set ``bat_data.control_variable`` for every battery.

        Returns
        -------
        Case
            Self, for method chaining

        Examples
        --------
        >>> case = create_case(CASES_DIR / "csv" / "ieee13")
        >>> case.modify(load_mult=1.2, v_min=0.95, v_max=1.05)
        >>> v, pf = case.run_pf()
        """
        if control_variable is not None:
            warnings.warn(
                _CONTROL_VARIABLE_DEPRECATION, DeprecationWarning, stacklevel=2
            )
            if gen_control is not None:
                raise ValueError(_BOTH_CONTROLS_ERROR)
            gen_control = control_variable
        modify_case(
            self,
            load_mult=load_mult,
            gen_mult=gen_mult,
            gen_control=gen_control,
            bat_control=bat_control,
            v_swing=v_swing,
            v_min=v_min,
            v_max=v_max,
            cvr_p=cvr_p,
            cvr_q=cvr_q,
        )
        return self

    def _with_controls(
        self, gen_control: Optional[str], bat_control: Optional[str]
    ) -> "Case":
        """Return self, or a shallow copy whose device tables use the given modes.

        Only the overridden tables are copied, so this case is never changed.
        """
        if gen_control is None and bat_control is None:
            return self
        case = copy.copy(self)
        if gen_control is not None:
            case.gen_data = _with_control_column(
                self.gen_data, gen_control, "gen_control"
            )
        if bat_control is not None:
            case.bat_data = _with_control_column(
                self.bat_data, bat_control, "bat_control"
            )
        return case

    def copy(self) -> "Case":
        """
        Create a deep copy of this Case.

        Returns
        -------
        Case
            New Case with copied data
        """
        copied = Case(
            self.branch_data.copy(),
            self.bus_data.copy(),
            self.gen_data.copy() if self.gen_data is not None else None,
            self.cap_data.copy() if self.cap_data is not None else None,
            self.reg_data.copy() if self.reg_data is not None else None,
            self.bat_data.copy() if self.bat_data is not None else None,
            self.schedules.copy() if self.schedules is not None else None,
            start_step=self.start_step,
            n_steps=self.n_steps,
            delta_t=self.delta_t,
            ignore_schedule=self.ignore_schedule,
            ignore_gen=self.ignore_gen,
            ignore_bat=self.ignore_bat,
            ignore_cap=self.ignore_cap,
            ignore_reg=self.ignore_reg,
        )
        copied._source_path = self._source_path
        copied._modifications = dict(self._modifications)
        return copied

    def add_generator(
        self,
        name: str,
        phases: Optional[str] = None,
        p=0,
        q=0,
        s_rated=None,
        q_max=None,
        q_min=None,
    ):
        gen = self.gen_data.copy()
        i = gen.shape[0]
        _ids = self.bus_data.loc[self.bus_data.name == name, "id"].to_numpy()
        if len(_ids) == 0:
            raise ValueError(f"Bus {name} (type: {type(name)}) not found in bus_data.")
        _id = _ids[0]
        if _id in gen.loc[:, "id"].to_numpy():
            i = self.gen_data.loc[self.gen_data.id == _id, "id"].index[0]
        gen.at[i, "name"] = name
        gen.at[i, "id"] = _id
        bus_phases = self.bus_data.loc[self.bus_data.name == "13", "phases"].to_numpy()[
            0
        ]
        if phases is None:
            phases = bus_phases
        if s_rated is None:
            s_rated = (p**2 + q**2) ** (1 / 2) * 1.2
        n_phases = len(phases)
        p_phase = round(p / n_phases, 9)
        q_phase = round(q / n_phases, 9)
        s_rated_phase = round(s_rated / n_phases, 9)
        gen.loc[i, "phases"] = phases
        gen.loc[i, [f"s_{ph}_max" for ph in phases]] = s_rated_phase  # unlimited
        gen.loc[i, [f"p_{ph}" for ph in phases]] = p_phase  # unlimited
        gen.loc[i, [f"q_{ph}" for ph in phases]] = q_phase  # unlimited
        if q_max is None:
            q_max = s_rated
        if q_min is None:
            q_min = -s_rated
        gen.loc[i, ["q_a_max", "q_b_max", "q_c_max"]] = q_max  # unlimited
        gen.loc[i, ["q_a_min", "q_b_min", "q_c_min"]] = q_min  # unlimited

        gen.loc[:, ["p_a", "p_b", "p_c", "q_a", "q_b", "q_c"]] = (
            gen.loc[:, ["p_a", "p_b", "p_c", "q_a", "q_b", "q_c"]]
            .astype(float)
            .fillna(0.0)
        )
        gen.loc[:, [f"s_{a}_max" for a in "abc"]] = (
            gen.loc[:, [f"s_{a}_max" for a in "abc"]].astype(float).fillna(0.0)
        )
        self.gen_data = gen

    def add_capacitor(
        self,
        name: any,
        phases: Optional[str] = None,
        q=0,
    ):
        cap = self.cap_data.copy()
        i = cap.shape[0]
        _ids = self.bus_data.loc[self.bus_data.name == name, "id"].to_numpy()
        if len(_ids) == 0:
            raise ValueError(f"Bus {name} (type: {type(name)}) not found in bus_data.")
        _id = _ids[0]
        if _id in cap.loc[:, "id"].to_numpy():
            i = self.cap_data.loc[self.cap_data.id == _id, "id"].index[0]
        print(cap.name.dtype)
        cap.at[i, "name"] = str(name)
        cap.at[i, "id"] = _id
        bus_phases = self.bus_data.loc[self.bus_data.name == name, "phases"].to_numpy()[
            0
        ]
        if phases is None:
            phases = bus_phases
        n_phases = len(phases)
        q_phase = round(q / n_phases, 9)
        cap.loc[i, "phases"] = phases
        cap.loc[i, [f"q_{ph}" for ph in phases]] = q_phase  # unlimited
        cap.loc[i, [f"q_{ph}" for ph in phases]] = (
            cap.loc[i, [f"q_{ph}" for ph in phases]].astype(float).fillna(0.0)
        )
        self.cap_data = cap

    # -------------------------------------------------------------------------
    # Describe / Metadata Methods
    # -------------------------------------------------------------------------

    def _metadata(self) -> dict:
        """Return a dictionary summarising this Case (JSON-serialisable)."""
        n_gen = len(self.gen_data) if self.gen_data is not None else 0
        n_cap = len(self.cap_data) if self.cap_data is not None else 0
        n_reg = len(self.reg_data) if self.reg_data is not None else 0
        n_bat = len(self.bat_data) if self.bat_data is not None else 0

        gen_controls = {}
        if n_gen > 0 and "control_variable" in self.gen_data.columns:
            gen_controls = self.gen_data["control_variable"].value_counts().to_dict()

        sched_cols = (
            [c for c in self.schedules.columns if c != "time"]
            if self.schedules is not None
            else []
        )
        sched_summary = {}
        steps = range(self.start_step, self.start_step + self.n_steps)
        for c in sched_cols:
            vals = [
                float(self.schedules.at[t, c])
                for t in steps
                if t in self.schedules.index
            ]
            if vals:
                sched_summary[c] = {"min": min(vals), "max": max(vals)}

        return {
            "buses": len(self.bus_data),
            "branches": len(self.branch_data),
            "generators": n_gen,
            "capacitors": n_cap,
            "regulators": n_reg,
            "batteries": n_bat,
            "start_step": self.start_step,
            "n_steps": self.n_steps,
            "delta_t": self.delta_t,
            "ignore_schedule": self.ignore_schedule,
            "ignore_gen": self.ignore_gen,
            "ignore_bat": self.ignore_bat,
            "ignore_cap": self.ignore_cap,
            "ignore_reg": self.ignore_reg,
            "generator_controls": gen_controls,
            "schedule_columns": sched_cols,
            "schedule_summary": sched_summary,
        }

    def _replay_metadata(self) -> dict:
        """Return scenario metadata needed to reproduce this case."""
        return {
            "modifications": dict(self._modifications),
            "replay_source": "snapshot",
        }

    def _construction_kwargs(self) -> dict:
        """Kwargs needed by ``create_case`` to reconstruct this Case from CSVs.

        These are the time-series and ``ignore_*`` flags that aren't captured in
        the saved CSV input files themselves but are required for an identical
        reconstruction via ``create_case``.
        """
        return {
            "start_step": self.start_step,
            "n_steps": self.n_steps,
            "delta_t": self.delta_t,
            "ignore_schedule": self.ignore_schedule,
            "ignore_gen": self.ignore_gen,
            "ignore_bat": self.ignore_bat,
            "ignore_cap": self.ignore_cap,
            "ignore_reg": self.ignore_reg,
        }

    def describe(self) -> str:
        """Return a human-readable summary of this Case.

        Returns
        -------
        str
            Multi-line description including network size, equipment counts,
            time-series settings, and schedule multiplier ranges.
        """
        m = self._metadata()
        lines = [
            "Case Summary",
            "=" * 40,
            f"  Buses:       {m['buses']}",
            f"  Branches:    {m['branches']}",
            f"  Generators:  {m['generators']}",
            f"  Capacitors:  {m['capacitors']}",
            f"  Regulators:  {m['regulators']}",
            f"  Batteries:   {m['batteries']}",
            "",
            "Time Series",
            "-" * 40,
            f"  start_step:       {m['start_step']}",
            f"  n_steps:          {m['n_steps']}",
            f"  delta_t:          {m['delta_t']} h",
            f"  ignore_schedule:  {m['ignore_schedule']}",
            f"  ignore_gen:       {m['ignore_gen']}",
            f"  ignore_bat:       {m['ignore_bat']}",
            f"  ignore_cap:       {m['ignore_cap']}",
            f"  ignore_reg:       {m['ignore_reg']}",
        ]
        if m["generator_controls"]:
            lines += ["", "Generator Controls", "-" * 40]
            for cv, count in m["generator_controls"].items():
                label = cv if cv else '""  (constant PQ)'
                lines.append(f"  {label}: {count}")
        if m["schedule_summary"]:
            lines += ["", "Schedule Columns", "-" * 40]
            for col, stats in m["schedule_summary"].items():
                lines.append(f"  {col}: min={stats['min']:.4g}, max={stats['max']:.4g}")
        else:
            lines += ["", "Schedules: none (all multipliers = 1.0)"]
        text = "\n".join(lines)
        print(text)
        return text

    # -------------------------------------------------------------------------
    # Save/Export Methods
    # -------------------------------------------------------------------------

    def save(self, output_dir: Path | str) -> None:
        """
        Save case input data to CSV files and a ``case_metadata.json``
        summary.

        Parameters
        ----------
        output_dir : Path or str
            Directory to save case data
        """
        import json

        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)

        self.branch_data.to_csv(output_dir / "branch_data.csv", index=False)
        self.bus_data.to_csv(output_dir / "bus_data.csv", index=False)
        if self.gen_data is not None:
            self.gen_data.to_csv(output_dir / "gen_data.csv", index=False)
        if self.cap_data is not None:
            self.cap_data.to_csv(output_dir / "cap_data.csv", index=False)
        if self.reg_data is not None:
            self.reg_data.to_csv(output_dir / "reg_data.csv", index=False)
        if self.bat_data is not None:
            self.bat_data.to_csv(output_dir / "bat_data.csv", index=False)
        if self.schedules is not None:
            self.schedules.to_csv(output_dir / "schedules.csv", index=False)

        with open(output_dir / "case_metadata.json", "w") as f:
            json.dump(self._metadata(), f, indent=2)


def replay(run_config_path: Path | str):
    """Reproduce a previous analysis run from a unified ``run_config.json``.

    The config contains the case source path (resolved relative to the config
    file's location), the construction kwargs for ``create_case``, and the
    original method call with its arguments.

    Parameters
    ----------
    run_config_path : Path or str
        Path to a ``run_config.json`` file written by ``PowerFlowResult.save()``.

    Returns
    -------
    PowerFlowResult
        The result of re-executing the recorded call.

    Raises
    ------
    ValueError
        If the run was marked non-replayable (e.g. a custom Callable objective).
    """
    import json

    run_config_path = Path(run_config_path)
    with open(run_config_path) as f:
        config = json.load(f)

    schema_version = config.get("schema_version")
    if schema_version != 1:
        raise ValueError(
            f"Unsupported run_config schema_version: {schema_version} "
            f"(this distopf supports version 1)"
        )

    call = config["call"]
    if not call.get("replayable", True):
        bad = [
            k
            for k, v in call["arguments"].items()
            if isinstance(v, dict) and v.get("__nonserializable__")
        ]
        raise ValueError(f"Run is not replayable (non-serializable args: {bad})")

    case_info = config["case"]
    case_path = Path(case_info["path"])
    if not case_path.is_absolute():
        case_path = (run_config_path.parent / case_path).resolve()

    # Explicit replay_source takes precedence. For hand-authored scenario
    # configs (such as benchmarking configs) whose path is a base case, infer
    # "base" when the field is absent. Legacy saved results point at their
    # materialized ``input`` directory and therefore default to "snapshot".
    replay_source = case_info.get("replay_source")
    if replay_source is None:
        replay_source = "snapshot" if case_path.name == "input" else "base"
    if replay_source not in {"snapshot", "base"}:
        raise ValueError(
            f"Unsupported replay_source: {replay_source!r}; "
            "expected 'snapshot' or 'base'"
        )
    if replay_source == "base":
        # Hand-authored benchmark configs already use ``case.path`` as the
        # immutable base case. Saved result configs may additionally provide a
        # distinct ``base_path`` while keeping ``path`` pointed at ``input``.
        base_path = case_info.get("base_path", case_info["path"])
        case_path = Path(base_path)
        if not case_path.is_absolute():
            case_path = (run_config_path.parent / case_path).resolve()

    case = create_case(
        case_path,
        model_type=case_info.get("source"),
        **case_info.get("kwargs", {}),
    )
    if replay_source == "base":
        case.modify(**case_info.get("modifications", {}))

    method = call["method"]
    arguments = dict(call["arguments"])
    if method in {"run_enapp", "run_admm"}:
        if (
            arguments.get("solve_callback") is not None
            or arguments.get("iteration_callback") is not None
        ):
            raise ValueError(
                "Distributed replay does not support solve_callback or "
                "iteration_callback"
            )
    return getattr(case, method)(**arguments)


def run(run_config_path: Path | str):
    return replay(run_config_path)


def _validate_area_info(area_info: dict[str, dict[str, list]]) -> None:
    """Validate the JSON-safe topology contract used by spatial solvers."""
    import json

    if not isinstance(area_info, dict) or not area_info:
        raise ValueError("area_info must be a non-empty dictionary")
    try:
        json.dumps(area_info)
    except (TypeError, ValueError) as exc:
        raise ValueError("area_info must be JSON-serializable") from exc

    required = {"up_buses", "up_areas", "down_areas"}
    for area_name, info in area_info.items():
        if not isinstance(area_name, str) or not isinstance(info, dict):
            raise ValueError("area_info keys must be strings and values dictionaries")
        missing = required.difference(info)
        if missing:
            raise ValueError(
                f"area_info[{area_name!r}] is missing required fields: "
                f"{sorted(missing)}"
            )
        for field in required:
            if not isinstance(info[field], list):
                raise ValueError(f"area_info[{area_name!r}][{field!r}] must be a list")
        if len(info["up_buses"]) != 1:
            raise ValueError(
                f"area_info[{area_name!r}]['up_buses'] must contain exactly one bus"
            )


def create_case(
    data_path: Path,
    model_type: Optional[str] = None,
    start_step: int = 0,
    n_steps: int = 1,
    delta_t: float = 1,
    ignore_schedule: bool = False,
    ignore_gen: bool = False,
    ignore_bat: bool = False,
    ignore_cap: bool = False,
    ignore_reg: bool = False,
    delta_to_wye: bool = False,
) -> Case:
    """
    Create a Case object from various input formats.

    Automatically detects the model type based on file/directory structure
    if model_type is not specified.

    Parameters
    ----------
    data_path : Path
        Path to the model data. Can be:
        - Directory containing CSV files
        - OpenDSS .dss file
        - CIM .xml file
    model_type : Optional[str]
        Explicitly specify the model type. Options:
        - "csv": CSV directory
        - "dss" or "opendss": OpenDSS file
        - "cim": CIM XML file
        - None: Auto-detect based on path
    delta_to_wye : bool
        OpenDSS input only: rewrite 3-phase transformer windings as wye before
        converting, since the OPF models have no delta model.

    Returns
    -------
    Case
        Case object with loaded data

    Raises
    ------
    FileNotFoundError
        If the specified path does not exist
    ValueError
        If the model type cannot be determined or is unsupported
    """

    # Convert to Path object if string
    data_path = Path(data_path)

    if not data_path.exists():
        raise FileNotFoundError(f"Path does not exist: {data_path}")

    # Auto-detect model type if not specified
    if model_type is None:
        model_type = _detect_model_type(data_path)

    # Normalize model type
    model_type = model_type.lower().strip()

    # Route to appropriate function based on model type
    if model_type == "csv":
        case = create_case_from_csv(
            data_path,
            start_step=start_step,
            n_steps=n_steps,
            delta_t=delta_t,
            ignore_schedule=ignore_schedule,
            ignore_gen=ignore_gen,
            ignore_bat=ignore_bat,
            ignore_cap=ignore_cap,
            ignore_reg=ignore_reg,
        )
    elif model_type in ["dss", "opendss"]:
        case = create_case_from_dss(
            data_path,
            start_step=start_step,
            n_steps=n_steps,
            delta_t=delta_t,
            ignore_schedule=ignore_schedule,
            ignore_gen=ignore_gen,
            ignore_bat=ignore_bat,
            ignore_cap=ignore_cap,
            ignore_reg=ignore_reg,
            delta_to_wye=delta_to_wye,
        )
    elif model_type == "cim":
        case = create_case_from_cim(
            data_path,
            start_step=start_step,
            n_steps=n_steps,
            delta_t=delta_t,
            ignore_schedule=ignore_schedule,
            ignore_gen=ignore_gen,
            ignore_bat=ignore_bat,
            ignore_cap=ignore_cap,
            ignore_reg=ignore_reg,
        )
    else:
        raise ValueError(
            f"Unsupported model type: '{model_type}'. "
            f"Supported types are: 'csv', 'dss', 'opendss', 'cim'"
        )

    case._source_path = str(data_path.resolve())
    return case


def _detect_model_type(data_path: Path) -> str:
    """
    Automatically detect the model type based on file/directory structure.

    Parameters
    ----------
    data_path : Path
        Path to examine

    Returns
    -------
    str
        Detected model type: "csv", "dss", or "cim"

    Raises
    ------
    ValueError
        If model type cannot be determined
    """

    if data_path.is_file():
        # Check file extension
        suffix = data_path.suffix.lower()

        if suffix == ".dss":
            return "dss"
        elif suffix == ".xml":
            # Could be CIM or other XML format
            # For now, assume CIM if it's XML
            # Could add more sophisticated detection by reading file content
            return "cim"
        else:
            raise ValueError(
                f"Cannot determine model type for file: {data_path}. "
                f"Expected .dss or .xml extension, got: {suffix}"
            )

    elif data_path.is_dir():
        # Check for CSV files
        csv_files = {
            "branch_data.csv": data_path / "branch_data.csv",
            "bus_data.csv": data_path / "bus_data.csv",
            "gen_data.csv": data_path / "gen_data.csv",
            "cap_data.csv": data_path / "cap_data.csv",
            "reg_data.csv": data_path / "reg_data.csv",
        }

        # Check if we have at least the essential CSV files
        essential_files = ["branch_data.csv", "bus_data.csv"]
        has_essential = all(csv_files[file].exists() for file in essential_files)

        if has_essential:
            return "csv"

        # Check for OpenDSS files in directory
        dss_files = list(data_path.glob("*.dss"))
        if dss_files:
            # If there are DSS files, this might be a DSS directory
            # But our current implementation expects a single .dss file
            raise ValueError(
                "Directory contains .dss files but create_case() expects a single .dss file. "
                "Please specify the exact .dss file path instead of the directory."
            )

        # Check for CIM files in directory
        xml_files = list(data_path.glob("*.xml"))
        if xml_files:
            # Similar issue as with DSS
            raise ValueError(
                "Directory contains .xml files but create_case() expects a single .xml file. "
                "Please specify the exact .xml file path instead of the directory."
            )

        raise ValueError(
            f"Cannot determine model type for directory: {data_path}. "
            f"Expected CSV files (branch_data.csv, bus_data.csv) not found."
        )

    else:
        raise ValueError(f"Path is neither a file nor a directory: {data_path}")


def _validate_case_data(case: Case) -> None:
    """
    Validate that the Case has the minimum required data.

    Parameters
    ----------
    case : Case
        Case object to validate

    Raises
    ------
    ValueError
        If essential data is missing
    """

    if case.bus_data is None or len(case.bus_data) == 0:
        raise ValueError("Case must contain bus data")

    if case.branch_data is None or len(case.branch_data) == 0:
        raise ValueError("Case must contain branch data")

    # Check for a real or decomposed input swing bus.
    if case.bus_data is not None:
        swing_mask = case.bus_data.bus_type.isin(SOURCE_BUS_TYPES)
        swing_buses = case.bus_data[swing_mask]
        if len(swing_buses) == 0:
            raise ValueError("Case must contain at least one SWING or IN bus")
        elif len(swing_buses) > 1:
            raise ValueError("Case cannot contain more than one SWING or IN bus")


# Enhanced versions of existing functions with better error handling
def create_case_from_csv(
    data_path: Path,
    start_step: int = 0,
    n_steps: int = 1,
    delta_t: float = 1,
    ignore_schedule: bool = False,
    ignore_gen: bool = False,
    ignore_bat: bool = False,
    ignore_cap: bool = False,
    ignore_reg: bool = False,
) -> Case:
    """Enhanced version with better error handling and validation."""

    if not data_path.exists():
        raise FileNotFoundError(f"Path does not exist: {data_path}")

    if data_path.is_file():
        raise ValueError(
            f"Expected directory containing CSV files, got file: {data_path}"
        )

    if not data_path.is_dir():
        raise ValueError(f"Path is not a directory: {data_path}")

    # Initialize data variables
    branch_data = None
    bus_data = None
    gen_data = None
    cap_data = None
    reg_data = None
    bat_data = None
    schedules = None

    # Load CSV files
    csv_files = {
        "branch_data": data_path / "branch_data.csv",
        "bus_data": data_path / "bus_data.csv",
        "gen_data": data_path / "gen_data.csv",
        "cap_data": data_path / "cap_data.csv",
        "reg_data": data_path / "reg_data.csv",
        "bat_data": data_path / "bat_data.csv",
        "schedules": data_path / "schedules.csv",
    }

    try:
        # Load branch data (required)
        if csv_files["branch_data"].exists():
            branch_data = pd.read_csv(csv_files["branch_data"], header=0)
        else:
            raise FileNotFoundError(
                f"Required file not found: {csv_files['branch_data']}"
            )

        # Load bus data (required)
        if csv_files["bus_data"].exists():
            bus_data = pd.read_csv(csv_files["bus_data"], header=0, dtype={"name": str})
        else:
            raise FileNotFoundError(f"Required file not found: {csv_files['bus_data']}")

        # Load optional files
        if csv_files["gen_data"].exists():
            gen_data = pd.read_csv(
                csv_files["gen_data"],
                header=0,
                dtype={"device_name": str, "bus_name": str},
            )

        if csv_files["cap_data"].exists():
            cap_data = pd.read_csv(
                csv_files["cap_data"],
                header=0,
                dtype={"device_name": str, "bus_name": str},
            )

        if csv_files["reg_data"].exists():
            reg_data = pd.read_csv(csv_files["reg_data"], header=0)

        if csv_files["bat_data"].exists():
            bat_data = pd.read_csv(
                csv_files["bat_data"],
                header=0,
                dtype={"device_name": str, "bus_name": str},
            )

        if csv_files["schedules"].exists():
            schedules = pd.read_csv(csv_files["schedules"], header=0)

    except Exception as e:
        raise ValueError(f"Error reading CSV files from {data_path}: {e}")

    # Create and validate case
    case = Case(
        branch_data,
        bus_data,
        gen_data,
        cap_data,
        reg_data,
        bat_data,
        schedules,
        start_step=start_step,
        n_steps=n_steps,
        delta_t=delta_t,
        ignore_schedule=ignore_schedule,
        ignore_gen=ignore_gen,
        ignore_bat=ignore_bat,
        ignore_cap=ignore_cap,
        ignore_reg=ignore_reg,
    )

    _validate_case_data(case)
    return case


def create_case_from_dss(
    data_path: Path,
    start_step: int = 0,
    n_steps: int = 1,
    delta_t: float = 1,
    ignore_schedule: bool = False,
    ignore_gen: bool = False,
    ignore_bat: bool = False,
    ignore_cap: bool = False,
    ignore_reg: bool = False,
    delta_to_wye: bool = False,
) -> Case:
    """Enhanced version with better error handling."""

    if not data_path.exists():
        raise FileNotFoundError(f"OpenDSS file does not exist: {data_path}")

    if not data_path.is_file():
        raise ValueError(f"Expected OpenDSS file, got directory: {data_path}")

    if data_path.suffix.lower() != ".dss":
        raise ValueError(f"Expected .dss file extension, got: {data_path.suffix}")

    try:
        # Lazy import to avoid loading opendssdirect at module load time
        from distopf.dss_importer import DSSToCSVConverter

        dss_parser = DSSToCSVConverter(
            data_path,
            schedule_steps=start_step + n_steps,
            delta_to_wye=delta_to_wye,
        )
        case = Case(
            dss_parser.branch_data,
            dss_parser.bus_data,
            dss_parser.gen_data,
            dss_parser.cap_data,
            dss_parser.reg_data,
            bat_data=dss_parser.bat_data,
            schedules=dss_parser.schedules,
            start_step=start_step,
            n_steps=n_steps,
            delta_t=delta_t,
            ignore_schedule=ignore_schedule,
            ignore_gen=ignore_gen,
            ignore_bat=ignore_bat,
            ignore_cap=ignore_cap,
            ignore_reg=ignore_reg,
        )
        _validate_case_data(case)
        return case

    except Exception as e:
        raise ValueError(f"Error converting OpenDSS file {data_path}: {e}")


def create_case_from_cim(
    data_path: Path,
    start_step: int = 0,
    n_steps: int = 1,
    delta_t: float = 1,
    ignore_schedule: bool = False,
    ignore_gen: bool = False,
    ignore_bat: bool = False,
    ignore_cap: bool = False,
    ignore_reg: bool = False,
) -> Case:
    """Enhanced version with better error handling."""

    if not data_path.exists():
        raise FileNotFoundError(f"CIM file does not exist: {data_path}")

    if not data_path.is_file():
        raise ValueError(f"Expected CIM XML file, got directory: {data_path}")

    if data_path.suffix.lower() != ".xml":
        raise ValueError(f"Expected .xml file extension, got: {data_path.suffix}")

    try:
        # Lazy import to avoid loading cimgraph at module load time
        from distopf.cim_importer import CIMToCSVConverter
    except ImportError as e:
        raise ImportError(
            "CIM file support requires optional dependencies. "
            "Install them with: pip install distopf[cim]"
        ) from e

    try:
        cim_parser = CIMToCSVConverter(data_path)
        data = cim_parser.convert()

        case = Case(
            data["branch_data"],
            data["bus_data"],
            data["gen_data"],
            data["cap_data"],
            data["reg_data"],
            start_step=start_step,
            n_steps=n_steps,
            delta_t=delta_t,
            ignore_schedule=ignore_schedule,
            ignore_gen=ignore_gen,
            ignore_bat=ignore_bat,
            ignore_cap=ignore_cap,
            ignore_reg=ignore_reg,
        )
        _validate_case_data(case)
        return case

    except Exception as e:
        raise ValueError(f"Error converting CIM file {data_path}: {e}")


def modify_case(
    case: Case,
    load_mult=None,
    gen_mult=None,
    v_swing=None,
    v_min=None,
    v_max=None,
    cvr_p=None,
    cvr_q=None,
    gen_control=None,
    bat_control=None,
):
    modifications = {
        key: value
        for key, value in {
            "load_mult": load_mult,
            "gen_mult": gen_mult,
            "gen_control": gen_control,
            "bat_control": bat_control,
            "v_swing": v_swing,
            "v_min": v_min,
            "v_max": v_max,
            "cvr_p": cvr_p,
            "cvr_q": cvr_q,
        }.items()
        if value is not None
    }
    case._modifications.update(modifications)

    # Modify load multiplier
    if load_mult is not None:
        case.bus_data.loc[:, ["pl_a", "ql_a", "pl_b", "ql_b", "pl_c", "ql_c"]] *= (
            load_mult
        )
        if "pl_s1" in case.bus_data.columns:
            case.bus_data.loc[:, ["pl_s1"]] *= load_mult
        if "pl_s2" in case.bus_data.columns:
            case.bus_data.loc[:, ["pl_s2"]] *= load_mult
        if "pl_s1s2" in case.bus_data.columns:
            case.bus_data.loc[:, ["pl_s1s2"]] *= load_mult
        if "ql_s1" in case.bus_data.columns:
            case.bus_data.loc[:, ["ql_s1"]] *= load_mult
        if "ql_s2" in case.bus_data.columns:
            case.bus_data.loc[:, ["ql_s2"]] *= load_mult
        if "ql_s1s2" in case.bus_data.columns:
            case.bus_data.loc[:, ["ql_s1s2"]] *= load_mult
    # Modify generation multiplier
    if gen_mult is not None and case.gen_data is not None:
        case.gen_data.loc[:, ["p_a", "p_b", "p_c"]] *= gen_mult
        case.gen_data.loc[:, ["q_a", "q_b", "q_c"]] *= gen_mult
        case.gen_data.loc[:, ["s_a_max", "s_b_max", "s_c_max"]] *= gen_mult
        if "p_s1" in case.gen_data.columns:
            case.gen_data.loc[:, ["p_s1"]] *= gen_mult
        if "p_s2" in case.gen_data.columns:
            case.gen_data.loc[:, ["p_s2"]] *= gen_mult
        if "s_s1_max" in case.gen_data.columns:
            case.gen_data.loc[:, ["s_s1_max"]] *= gen_mult
        if "s_s2_max" in case.gen_data.columns:
            case.gen_data.loc[:, ["s_s2_max"]] *= gen_mult
    # Modify control modes
    if gen_control is not None:
        case.gen_data = _with_control_column(case.gen_data, gen_control, "gen_control")
    if bat_control is not None:
        case.bat_data = _with_control_column(case.bat_data, bat_control, "bat_control")

    # Modify swing voltage
    if v_swing is not None:
        case.bus_data.loc[
            case.bus_data.bus_type.isin(SOURCE_BUS_TYPES),
            ["v_a", "v_b", "v_c"],
        ] = v_swing

    if v_min is not None:
        case.bus_data.loc[:, "v_min"] = v_min

    if v_max is not None:
        case.bus_data.loc[:, "v_max"] = v_max

    if cvr_p is not None:
        case.bus_data.loc[:, "cvr_p"] = cvr_p

    if cvr_q is not None:
        case.bus_data.loc[:, "cvr_q"] = cvr_q

    return case
