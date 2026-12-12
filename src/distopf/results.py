"""Unified result dataclasses for power flow and OPF analysis.

This module provides standard result containers that work across all solver
backends (matrix, pyomo, matrix_bess, FBS). The goal is to provide a consistent
API regardless of which solver was used.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional
import pandas as pd
import json

_FIELD_ALIASES = {
    "p_flows": "active_power_flows",
    "q_flows": "reactive_power_flows",
    "p_gens": "active_power_generation",
    "q_gens": "reactive_power_generation",
    "p_loads": "active_power_loads",
    "q_loads": "reactive_power_loads",
    "q_caps": "capacitor_reactive_power",
    "p_bats": "battery_active_power",
    "q_bats": "battery_reactive_power",
}

# Phase columns of the wide result tables, in display order.
PHASE_COLUMNS = ("a", "b", "c", "s1", "s2")
# Bus types that inject power from outside the network (same set plot_network marks).
SOURCE_BUS_TYPES = ("SWING", "SWING_FREE", "IN")


def _by_t_and_phase(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Sum a wide result table over its rows, per time step: one column per phase."""
    if df is None or len(df) == 0:
        return None
    columns = [c for c in (*PHASE_COLUMNS, "value") if c in df.columns]
    if "t" not in df.columns:
        df = df.assign(t=0)
    return df.groupby("t")[columns].sum()


@dataclass
class PowerFlowResult:
    """Unified result container for power flow and OPF analysis.

    This dataclass provides a standard interface for accessing results
    from any solver backend (matrix, pyomo, matrix_bess, FBS). It also
    supports benchmarking and cross-backend comparison via optional
    backend metadata fields.

    Attributes
    ----------
    voltages : pd.DataFrame or None
        Bus voltage magnitudes (p.u.)
    voltage_angles : pd.DataFrame or None
        Bus voltage angles (degrees) - primarily from FBS
    active_power_flows : pd.DataFrame or None
        Branch active power flows (p.u.)
    reactive_power_flows : pd.DataFrame or None
        Branch reactive power flows (p.u.)
    active_power_generation : pd.DataFrame or None
        Generator active power outputs (p.u.)
    reactive_power_generation : pd.DataFrame or None
        Generator reactive power outputs (p.u.)
    active_power_loads : pd.DataFrame or None
        Load active power (p.u.)
    reactive_power_loads : pd.DataFrame or None
        Load reactive power (p.u.)
    battery_active_power : pd.DataFrame or None
        Battery active power (p.u.)
    battery_reactive_power : pd.DataFrame or None
        Battery reactive power (p.u.)
    capacitor_reactive_power : pd.DataFrame or None
        Capacitor reactive power (p.u.)
    currents : pd.DataFrame or None
        Branch currents (p.u.) - primarily from FBS
    current_angles : pd.DataFrame or None
        Branch current angles (degrees) - primarily from FBS
    objective_value : float or None
        Objective function value (for OPF)
    converged : bool
        Whether the solver converged successfully
    iterations : int or None
        Number of solver iterations (if available)
    solver_status : str
        Solver status message
    solve_time : float or None
        Solution time in seconds (if available)
    solver : str
        Name of the solver used ("matrix", "pyomo", "matrix_bess", "fbs")
    backend : str or None
        Backend identifier for benchmarking (e.g., "pyomo", "matrix_bess", "matrix", "fbs")
    termination_condition : str or None
        Solver termination condition (e.g., "optimal", "infeasible", "unbounded")
    error_message : str or None
        Error details if solve failed
    case_name : str or None
        Case identifier for benchmarking and result tracking
    area_results : dict[str, PowerFlowResult] or None
        Per-area results for ENAPP/decomposed solves.
    boundary_error_per_iter : list[float] or None
        Boundary mismatch metric over ENAPP iterations.
    enapp_iterations : int or None
        Number of ENAPP coordination iterations.
    enapp_runtime : float or None
        Total ENAPP runtime in seconds.
    enapp_parallel_used : bool or None
        Whether ENAPP multiprocessing remained enabled throughout solve.
    raw_result : Any
        Raw result object from the underlying solver (for advanced access)
    model : Any
        The optimization model (if applicable)
    case : Any
        Reference to the Case object (if applicable)

    Examples
    --------
    >>> result = case.run_opf("loss_min")
    >>> print(result.voltages.head())
    >>> print(f"Objective: {result.objective_value}")
    >>> print(f"Converged: {result.converged}")
    """

    # Core power flow results
    voltages: Optional[pd.DataFrame] = None
    voltage_angles: Optional[pd.DataFrame] = None
    active_power_flows: Optional[pd.DataFrame] = None
    reactive_power_flows: Optional[pd.DataFrame] = None

    # Generator results
    active_power_generation: Optional[pd.DataFrame] = None
    reactive_power_generation: Optional[pd.DataFrame] = None

    # Load results
    active_power_loads: Optional[pd.DataFrame] = None
    reactive_power_loads: Optional[pd.DataFrame] = None

    # Battery results
    battery_active_power: Optional[pd.DataFrame] = None
    battery_reactive_power: Optional[pd.DataFrame] = None
    p_discharge: Optional[pd.DataFrame] = None
    p_charge: Optional[pd.DataFrame] = None
    soc: Optional[pd.DataFrame] = None

    # Capacitor results
    capacitor_reactive_power: Optional[pd.DataFrame] = None

    # Regulator results
    tap_ratios: Optional[pd.DataFrame] = None

    # Mixed integer variables (access via raw_result for binary vars like u_cap, u_reg)
    reg_taps: Optional[pd.DataFrame] = None
    z_caps: Optional[pd.DataFrame] = None
    u_caps: Optional[pd.DataFrame] = None

    # Current results (FBS-specific, but available from any solver if computed)
    currents: Optional[pd.DataFrame] = None
    current_angles: Optional[pd.DataFrame] = None

    # Dual variables (populated when duals=True, Pyomo only)
    dual_power_balance_p: Optional[pd.DataFrame] = None
    dual_power_balance_q: Optional[pd.DataFrame] = None
    dual_voltage_drop: Optional[pd.DataFrame] = None
    dual_voltage_limits_lower: Optional[pd.DataFrame] = None
    dual_voltage_limits_upper: Optional[pd.DataFrame] = None

    # Solver metadata
    metadata: Optional[dict] = (
        None  # Additional solver metadata (e.g., solver options, logs)
    )
    objective_value: Optional[float] = None
    converged: bool = True
    iterations: Optional[int] = None
    solver_status: str = "optimal"
    solve_time: Optional[float] = None
    solver: str = "unknown"
    result_type: str = (
        "opf"  # "pf" for power flow, "opf" for optimal power flow, "fbs" for FBS
    )
    log: str = ""
    solver_metrics: Optional[dict] = field(default=None)
    # case metadata
    backend: Optional[str] = None  # e.g., "pyomo", "matrix_bess", "matrix", "fbs"
    termination_condition: Optional[str] = (
        None  # e.g., "optimal", "infeasible", "unbounded"
    )
    error_message: Optional[str] = None  # Error details if solve failed
    case_name: Optional[str] = None  # Case identifier for benchmarking

    # Distributed solver metadata
    area_results: Optional[dict[str, "PowerFlowResult"]] = None
    boundary_error_per_iter: Optional[list[float]] = None
    iteration_summaries: Optional[pd.DataFrame] = None
    area_iteration_summaries: Optional[pd.DataFrame] = None
    enapp_iterations: Optional[int] = None
    enapp_runtime: Optional[float] = None
    enapp_parallel_used: Optional[bool] = None

    # The OPF result whose setpoints this power flow evaluated (set by
    # ``Case.run_pf(opf_result=...)``), so its solver data and tables are kept.
    opf_result: Optional["PowerFlowResult"] = field(default=None, repr=False)

    # References (not included in repr for cleanliness)
    raw_result: Any = field(default=None, repr=False)
    model: Any = field(default=None, repr=False)
    case: Any = field(default=None, repr=False)

    def __getattr__(self, name):
        if name in _FIELD_ALIASES:
            return getattr(self, _FIELD_ALIASES[name])
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

    # -------------------------------------------------------------------------
    # Convenience methods
    # -------------------------------------------------------------------------

    @property
    def run_label(self) -> str:
        """Short description of how this result was produced.

        Built from the call recorded in ``metadata["call"]``, e.g.
        ``"lindist/matrix/OSQP · loss_min · control PQ"`` for ``run_opf`` or
        ``"OPENDSS power flow of OPF setpoints"`` for ``run_pf``. Falls back
        to the result type and solver.
        """
        call = (self.metadata or {}).get("call") or {}
        args = call.get("arguments") or {}
        if call.get("method") == "run_opf":
            from distopf.api import formulation_wrappers

            formulation = args.get("formulation") or "lindist"
            wrapper = args.get("wrapper") or (
                formulation_wrappers()[formulation][0]
                if args.get("formulation")
                else "pyomo"
            )
            method = "/".join(
                part for part in (formulation, wrapper, args.get("solver")) if part
            )
            objective = args.get("objective")
            if not isinstance(objective, str):
                objective = "custom objective"
            control = args.get("control_variable")
            control_text = (
                "case control" if control is None else f"control {control or 'none'}"
            )
            parts = [method, objective, control_text]
            if args.get("control_capacitors"):
                parts.append("switched caps")
            if args.get("control_regulators"):
                parts.append("regulator taps")
            return " · ".join(parts)
        if call.get("method") == "run_pf":
            solver = str(args.get("solver") or "fbs").upper()
            suffix = " of OPF setpoints" if args.get("opf_result") else ""
            return f"{solver} power flow{suffix}"
        return f"{self.result_type} ({self.solver})"

    def to_dict(self) -> dict:
        """Return all result attributes as a dictionary.

        Returns
        -------
        dict
            Dictionary with all result attributes
        """
        return asdict(self)

    def save(self, output_dir: Path | str) -> None:
        """Save results, input data, and a unified run config for replay."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Result DataFrames
        for name, val in self.to_dict().items():
            if val is not None and hasattr(val, "to_csv"):
                val.to_csv(output_dir / f"{name}.csv", index=False)

        # 2. Solver metrics
        solver_metrics = {
            "objective_value": self.objective_value,
            "converged": self.converged,
            "iterations": self.iterations,
            "solver_status": self.solver_status,
            "solve_time": self.solve_time,
            "solver": self.solver,
        }
        with open(output_dir / "solver_metrics.json", "w") as f:
            json.dump(solver_metrics, f, indent=2, default=str)

        # 3. Input data (writes input/*.csv and input/case_metadata.json)
        if self.case is not None:
            self.case.save(output_dir / "input")

        # 4. Unified run config — the single file replay needs
        if self.metadata and "call" in self.metadata:
            case_config = {
                "source": "csv",
                "path": "input",
                "replay_source": "snapshot",
                "kwargs": (
                    self.case._construction_kwargs() if self.case is not None else {}
                ),
                "modifications": (
                    self.case._replay_metadata()["modifications"]
                    if self.case is not None
                    else {}
                ),
            }
            if self.case is not None and self.case._source_path is not None:
                try:
                    import os

                    case_config["base_path"] = os.path.relpath(
                        self.case._source_path, output_dir.resolve()
                    )
                except ValueError:
                    # On platforms with different filesystem drives, retaining
                    # the absolute path is more useful than dropping provenance.
                    case_config["base_path"] = self.case._source_path

            run_config = {
                "schema_version": 1,
                "provenance": self.metadata.get("provenance", {}),
                "case": case_config,
                "call": self.metadata["call"],
            }
            if self.metadata.get("distributed_solver"):
                run_config["distributed"] = {
                    "solver": self.metadata["distributed_solver"],
                    "area_info": self.metadata.get("area_info", {}),
                }
            with open(output_dir / "run_config.json", "w") as f:
                json.dump(run_config, f, indent=2, default=str)

        # 5. Log file
        if self.log:
            with open(output_dir / "solver.log", "w") as f:
                f.write(self.log)

        # 6. The OPF this power flow evaluated, with its own metrics and log
        if self.opf_result is not None:
            self.opf_result.save(output_dir / "opf_result")

    def summary(self) -> str:
        """Return a summary string of the results.

        Returns
        -------
        str
            Human-readable summary of results
        """
        lines = [
            f"PowerFlowResult (solver={self.solver})",
            f"  Converged: {self.converged}",
            f"  Status: {self.solver_status}",
        ]

        if self.objective_value is not None:
            lines.append(f"  Objective: {self.objective_value:.6f}")

        if self.iterations is not None:
            lines.append(f"  Iterations: {self.iterations}")

        if self.solve_time is not None:
            lines.append(f"  Solve time: {self.solve_time:.3f}s")

        lines.append("")
        lines.append("  Available results:")

        for name, val in self.to_dict().items():
            if val is not None and hasattr(val, "shape"):
                lines.append(f"    {name}: {val.shape}")

        return "\n".join(lines)

    def system_totals_by_phase(self) -> dict[str, pd.DataFrame]:
        """The quantities of ``system_totals()``, each as a table indexed by time
        step ``t`` with a column per phase, in p.u.

        Keys are the ``system_totals()`` column names (``slack_p``, ``load_q``,
        ``loss_p``, ...); only quantities with data are included.
        """
        quantities: dict[str, pd.DataFrame] = {}
        if self.case is not None:
            bus_data = self.case.bus_data
            source_ids = bus_data.loc[bus_data.bus_type.isin(SOURCE_BUS_TYPES), "id"]
            for name, flows in (
                ("slack_p", self.active_power_flows),
                ("slack_q", self.reactive_power_flows),
            ):
                if flows is not None:
                    quantities[name] = _by_t_and_phase(
                        flows.loc[flows.fb.isin(source_ids)]
                    )
        for name, df in (
            ("load_p", self.active_power_loads),
            ("load_q", self.reactive_power_loads),
            ("generation_p", self.active_power_generation),
            ("generation_q", self.reactive_power_generation),
            ("capacitor_q", self.capacitor_reactive_power),
            ("battery_p", self.battery_active_power),
            ("battery_q", self.battery_reactive_power),
        ):
            quantities[name] = _by_t_and_phase(df)
        quantities = {k: v for k, v in quantities.items() if v is not None}

        for part in ("p", "q"):
            slack, load = f"slack_{part}", f"load_{part}"
            if slack in quantities and load in quantities:
                injections = [
                    v
                    for k, v in quantities.items()
                    if k.endswith(f"_{part}") and k != load
                ]
                total_injection = injections[0]
                for injection in injections[1:]:
                    total_injection = total_injection.add(injection, fill_value=0)
                quantities[f"loss_{part}"] = total_injection.sub(
                    quantities[load], fill_value=0
                )
        return quantities

    def system_totals(self) -> pd.DataFrame:
        """Total active and reactive power per time step, in p.u.

        Columns (only those with data are included):
        ``slack_p``/``slack_q`` (power leaving the slack bus; needs ``case``),
        ``load_p``/``load_q``, ``generation_p``/``generation_q``,
        ``capacitor_q``, ``battery_p``/``battery_q`` (positive = discharging),
        and ``loss_p``/``loss_q`` (all injections minus load; needs the slack).
        See ``system_totals_by_phase`` for the same quantities per phase.

        Returns
        -------
        pd.DataFrame
            Indexed by time step ``t``.
        """
        frame = pd.DataFrame(
            {k: v.sum(axis=1) for k, v in self.system_totals_by_phase().items()}
        )
        frame.index.name = "t"
        return frame

    # -------------------------------------------------------------------------
    # Plotting methods (delegate to plot module)
    # -------------------------------------------------------------------------

    def plot_voltages(self, t=None):
        """Plot bus voltage profile."""
        if self.voltages is None:
            raise RuntimeError("No voltage results available.")
        from distopf.plot import plot_voltages

        return plot_voltages(self.voltages, t=t)

    def plot_power_flows(self, t=None):
        """Plot branch power flows."""
        if self.active_power_flows is None or self.reactive_power_flows is None:
            raise RuntimeError("No results available.")
        from distopf.plot import plot_power_flows

        return plot_power_flows(self.active_power_flows, self.reactive_power_flows, t=t)

    def plot_gens(self, t=None):
        """Plot generator outputs."""
        if self.active_power_generation is None:
            raise RuntimeError("No generator results available.")
        from distopf.plot import plot_gens

        return plot_gens(
            self.active_power_generation, self.reactive_power_generation, t=t
        )

    def plot_batteries(self):
        """Plot battery power and state of charge over time."""
        if self.battery_active_power is None or self.soc is None:
            raise RuntimeError("No battery results available.")
        from distopf.plot import plot_batteries

        delta_t = self.case.delta_t if self.case is not None else None
        return plot_batteries(self.battery_active_power, self.soc, delta_t=delta_t)

    def plot_regulator_taps(self):
        """Heatmap of the regulator tap position chosen for each phase and time step."""
        if self.reg_taps is None or len(self.reg_taps) == 0:
            raise RuntimeError("No regulator tap results available.")
        from distopf.plot import plot_regulator_taps

        delta_t = self.case.delta_t if self.case is not None else None
        return plot_regulator_taps(self.reg_taps, self.tap_ratios, delta_t=delta_t)

    def plot_schedules(self):
        """Plot time-series schedules from the associated case.

        Returns
        -------
        fig : Plotly figure object
            Faceted line plot with one row per schedule variable

        Raises
        ------
        RuntimeError
            If no case reference available or case has no schedules
        """
        if self.case is None:
            raise RuntimeError("No case reference available in result.")
        return self.case.plot_schedules()

    def plot_network(
        self,
        v_min: float = 0.95,
        v_max: float = 1.05,
        show_phases: str = "abc",
        show_reactive_power: bool = False,
        t: Optional[int] = None,
        line_width: Optional[str] = None,
    ):
        """Plot network visualization with results.

        ``line_width`` picks the branch quantity drawn as line width: "p",
        "q", or (when the result has currents, e.g. from FBS or OpenDSS) "i",
        "i2r" or "i2x". See ``distopf.plot.plot_network``.
        """
        if self.voltages is None:
            raise RuntimeError("No results available.")
        from distopf.plot import plot_network

        return plot_network(
            self.case,
            result=self,
            v_min=v_min,
            v_max=v_max,
            show_phases=show_phases,
            show_reactive_power=show_reactive_power,
            t=t,
            line_width=line_width,
        )

    def plot_voltage_vs_distance(
        self,
        title: str = "Voltage vs Distance from Source",
        color_by: str = "algorithm",
        include_secondary_phases: bool = True,
        t=None,
    ):
        """Plot voltage magnitude vs nodal distance from source bus.

        Parameters
        ----------
        title : str, optional
            Plot title. Default: "Voltage vs Distance from Source"
        color_by : str, optional
            Column name to color by. Default: "algorithm"
        include_secondary_phases : bool, optional
            If False, only phases a, b, c are plotted. Default: True
        t : int, optional
            Time step to plot. Defaults to the first one.

        Returns
        -------
        fig : Plotly figure object

        Raises
        ------
        RuntimeError
            If no case reference or voltage results available
        """
        if self.case is None:
            raise RuntimeError("No case reference available in result.")
        if self.voltages is None:
            raise RuntimeError("No voltage results available.")
        from distopf.plot import plot_voltage_vs_distance

        return plot_voltage_vs_distance(
            self.case,
            self.voltages,
            title=title,
            color_by=color_by,
            include_secondary_phases=include_secondary_phases,
            t=t,
        )

    def plot_line_flow_vs_distance(
        self,
        power_type: str = "active",
        title: str = "Line Flow vs Distance from Source",
        color_by: str = "algorithm",
        include_secondary_phases: bool = True,
        t=None,
    ):
        """Plot line flow vs nodal distance from source bus.

        Parameters
        ----------
        power_type : str, optional
            Type of power to plot: "active" or "reactive". Default: "active"
        title : str, optional
            Plot title. Default: "Line Flow vs Distance from Source"
        color_by : str, optional
            Column name to color by. Default: "algorithm"
        include_secondary_phases : bool, optional
            If False, only phases a, b, c are plotted. Default: True
        t : int, optional
            Time step to plot. Defaults to the first one.

        Returns
        -------
        fig : Plotly figure object

        Raises
        ------
        RuntimeError
            If no case reference or power flow results available
        ValueError
            If power_type is not 'active' or 'reactive'
        """
        if self.case is None:
            raise RuntimeError("No case reference available in result.")
        from distopf.plot import plot_line_flow_vs_distance

        return plot_line_flow_vs_distance(
            self.case,
            self,
            title=title,
            color_by=color_by,
            include_secondary_phases=include_secondary_phases,
            t=t,
            power_type=power_type.lower(),
        )

    def plot_system_timeseries(self, per_phase: bool = False):
        """Plot voltage envelope and system totals over time, one panel each.

        ``per_phase=True`` draws every power quantity per phase instead of in
        total.
        """
        from distopf.plot import plot_system_timeseries

        return plot_system_timeseries(self, per_phase=per_phase)

    def plot_loads(self, t: Optional[int] = None):
        """Plot load active and reactive power at each bus."""
        if self.active_power_loads is None or self.reactive_power_loads is None:
            raise RuntimeError("No load results available.")
        from distopf.plot import plot_pq

        return plot_pq(self.active_power_loads, self.reactive_power_loads, t=t)

    def plot_gens_polar(self, t: Optional[int] = None):
        """Plot generator operating points (P, Q) in polar form."""
        if (
            self.active_power_generation is None
            or self.reactive_power_generation is None
        ):
            raise RuntimeError("No generator results available.")
        from distopf.plot import plot_polar

        return plot_polar(
            self.active_power_generation, self.reactive_power_generation, t=t
        )

    def compare_voltages(self, other: "PowerFlowResult", t: Optional[int] = None):
        """Plot this result's bus voltages next to ``other``'s."""
        from distopf.plot import compare_voltages

        return compare_voltages(
            self._require(self.voltages, "voltage"),
            self._require(other.voltages, "voltage"),
            t=t,
        )

    def plot_voltage_differences(
        self, other: "PowerFlowResult", t: Optional[int] = None
    ):
        """Plot bus voltage differences, this result minus ``other``."""
        from distopf.plot import voltage_differences

        return voltage_differences(
            self._require(self.voltages, "voltage"),
            self._require(other.voltages, "voltage"),
            t=t,
        )

    def compare_power_flows(
        self,
        other: "PowerFlowResult",
        power_type: str = "active",
        t: Optional[int] = None,
    ):
        """Plot this result's branch flows next to ``other``'s.

        ``power_type`` is "active" or "reactive".
        """
        from distopf.plot import compare_flows

        if power_type not in ("active", "reactive"):
            raise ValueError("power_type must be 'active' or 'reactive'.")
        attr = f"{power_type}_power_flows"
        return compare_flows(
            self._require(getattr(self, attr), "power flow"),
            self._require(getattr(other, attr), "power flow"),
            t=t,
        )

    @staticmethod
    def _require(table: Optional[pd.DataFrame], what: str) -> pd.DataFrame:
        if table is None:
            raise RuntimeError(f"No {what} results available.")
        return table

    def plot_bus(self, bus_id: int, t: Optional[int] = None):
        """Plot every result quantity at one bus over time.

        Parameters
        ----------
        bus_id : int
            Bus ``id`` (not name).
        t : int, optional
            Time step to mark with a vertical line.
        """
        from distopf.plot import plot_bus_timeseries

        return plot_bus_timeseries(self, bus_id, t=t)

    def report(
        self,
        path: Path | str = "distopf_report.html",
        include_plotlyjs: bool | str = True,
        open_browser: bool = False,
    ) -> Path:
        """Write a self-contained, tabbed HTML report of all available plots.

        Parameters
        ----------
        path : Path or str, optional
            Output HTML file. Default: "distopf_report.html"
        include_plotlyjs : bool or str, optional
            True (default) embeds plotly.js so the file works offline; "cdn"
            keeps the file small but needs internet access to render.
        open_browser : bool, optional
            Open the report in the default web browser. Default: False

        Returns
        -------
        Path
            Path of the written report.
        """
        from distopf.report import write_report

        return write_report(
            self, path, include_plotlyjs=include_plotlyjs, open_browser=open_browser
        )

    def dashboard(self, port: int = 8050, open_browser: bool = True, **run_kwargs):
        """Open this result (and its case) in the interactive Dash dashboard.

        Blocks until the server is stopped. Needs ``distopf[dashboard]``.
        Extra keyword arguments go to ``Dash.run`` (e.g. ``jupyter_mode="tab"``).
        """
        from distopf.dashboard import run_dashboard

        run_dashboard(result=self, port=port, open_browser=open_browser, **run_kwargs)


__all__ = ["PHASE_COLUMNS", "SOURCE_BUS_TYPES", "PowerFlowResult"]
