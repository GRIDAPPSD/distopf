"""Results of a solved gad_models model.

``PyoResult`` holds one DataFrame per model variable. Device variables are
keyed by ``device_name`` (plus the bus ``id``/``name``):

* device totals ``[device, t]`` (``p_gen``, ``q_gen``, ``p_pv``, ``q_pv``,
  ``p_bat``, ``q_bat``, ``p_charge``, ``p_discharge``, ``soc``, ``u_cap``):
  columns ``device_name, id, name, t, value``;
* per-phase device values ``[device, phase, t]`` (``q_cap``, ``z_cap``,
  ``p_load``, ``q_load``): ``device_name, id, name, t`` and one column per phase;
* ``u_reg[device, tap, t]``: ``device_name, fb, tb, from_name, to_name, t, tap,
  value`` (``tap`` is the raw index in ``tap_set``).

``PyoResult.devices`` maps each device table name (``"gen_data"``, ``"pv_data"``,
``"bat_data"``, ``"cap_data"``, ``"reg_data"``, ``"load_data"``) to one frame
with a row per device and time step. ``result_setpoints(result, t)`` turns it
into the setpoints that ``to_fbs_case`` and ``gad_case_to_dss`` consume.
"""

from math import sqrt

import pandas as pd
import pyomo.environ as pyo  # type: ignore

from distopf.gad_models.common.protocol import LindistModelProtocol
from distopf.gad_models.common.schema import DEVICE_TABLES

DEVICE_KEYS = ["device_name", "id", "name", "t"]
REG_KEYS = ["device_name", "fb", "tb", "from_name", "to_name", "t"]
PHASES = ("a", "b", "c", "s1", "s2")

# Device variable -> model dict mapping its device_name to the bus id.
_DEVICE_BUS_MAPS = {
    "p_gen": "gen_bus_by_device",
    "q_gen": "gen_bus_by_device",
    "p_pv": "pv_bus_by_device",
    "q_pv": "pv_bus_by_device",
    "q_cap": "cap_bus_by_device",
    "u_cap": "cap_bus_by_device",
    "z_cap": "cap_bus_by_device",
    "p_bat": "bat_bus_by_device",
    "q_bat": "bat_bus_by_device",
    "p_charge": "bat_bus_by_device",
    "p_discharge": "bat_bus_by_device",
    "soc": "bat_bus_by_device",
    "p_load": "load_bus_by_device",
    "q_load": "load_bus_by_device",
}

# Device constraints (by name prefix) -> model dict mapping device_name to the bus id.
_DEVICE_CONSTRAINT_MAPS = (
    (("gen_",), "gen_bus_by_device"),
    (("pv_",), "pv_bus_by_device"),
    (("cap_", "capacitor_", "z_cap_bounds"), "cap_bus_by_device"),
    (("bat_", "battery_", "storage", "net_discharge"), "bat_bus_by_device"),
    (("cvr_p_load", "cvr_q_load"), "load_bus_by_device"),
)

# Setpoint columns per device table, as read by to_fbs_case and gad_case_to_dss.
SETPOINT_COLUMNS = {
    "gen_data": ["p", "q"],
    "pv_data": ["p", "q"],
    "bat_data": ["p", "q"],
    "cap_data": ["u"],
    "reg_data": ["tap"],
}


class PyoResult:
    """Result container for Pyomo-based OPF solutions.

    Stores one DataFrame per model variable (see the module docstring), the
    device frames in ``devices``, ``reg_taps`` (one row per regulator and time
    step, when taps are controlled) and optionally dual variables.

    Parameters
    ----------
    model : pyo.ConcreteModel | LindistModelProtocol
        Solved Pyomo model
    objective_value : float, optional
        Objective function value
    extract_duals : bool, default False
        If True, extract dual variables from all constraints
    """

    def __init__(
        self,
        model: pyo.ConcreteModel | LindistModelProtocol,
        results,
        solve_time: float | None = None,
        log: str = "",
        objective_value: float | None = None,
        extract_duals: bool = False,
    ):
        self.model = model  # Store model reference for dual extraction
        self.results = results
        self.log = log
        self.voltages = get_voltages(model.v2)
        self.objective_value = objective_value
        self.solve_time = solve_time
        # Extract all variables
        vars = [
            att
            for att in model.__dict__.keys()
            if isinstance(getattr(model, att), pyo.Var)
        ]
        for var in vars:
            setattr(self, var, get_values(getattr(model, var)))

        self.validate_u_reg()
        if getattr(self, "u_reg", None) is not None:
            self.reg_taps = get_reg_taps(self.u_reg, model)
        self.devices = device_results(self)

        # Extract duals if requested and available
        if extract_duals and hasattr(model, "dual"):
            try:
                self._populate_common_duals(model)
            except KeyError as e:
                print(f"Warning: Could not extract duals for some constraints: {e}")

    def validate_u_reg(self):
        """Validate that u_reg variable is present and has only binary values."""
        if hasattr(self, "u_reg"):
            value = self.u_reg["value"]
            if ((value - value.round()).abs() > 1e-3).any():
                raise ValueError("u_reg DataFrame contains non-binary values.")
            self.u_reg["value"] = value.round()

    def _populate_common_duals(self, model: pyo.ConcreteModel | LindistModelProtocol):
        """Populate commonly-used dual attributes for convenience.

        Extracts duals for standard constraints and stores them as attributes:
        - dual_power_balance_p, dual_power_balance_q
        - dual_voltage_drop
        - dual_voltage_limits_lower, dual_voltage_limits_upper
        """
        common_constraints = [
            "power_balance_p",
            "power_balance_q",
            "voltage_drop",
            "voltage_limits",
        ]

        for constraint_name in common_constraints:
            if hasattr(model, constraint_name):
                duals_df = self.get_dual(constraint_name)
                if not duals_df.empty:
                    setattr(self, f"dual_{constraint_name}", duals_df)

    def get_dual(self, constraint_name: str) -> pd.DataFrame:
        """Extract duals from any constraint by name.

        Parameters
        ----------
        constraint_name : str
            Name of the constraint (e.g., "power_balance_p", "voltage_drop")

        Returns
        -------
        pd.DataFrame
            Tidy DataFrame with dual values, or empty DataFrame if constraint not found

        Examples
        --------
        >>> res = solve(model, duals=True)
        >>> duals = res.get_dual("power_balance_p")
        >>> custom_duals = res.get_dual("my_custom_constraint")
        """
        if not hasattr(self, "model"):
            raise RuntimeError("Model not stored in result. Cannot extract duals.")

        model = self.model
        if not hasattr(model, constraint_name):
            return pd.DataFrame()

        constraint = getattr(model, constraint_name)
        if not isinstance(constraint, pyo.Constraint):
            return pd.DataFrame()

        return get_constraint_duals_tidy(constraint, model)

    def get_all_duals(self) -> dict[str, pd.DataFrame]:
        """Extract duals from all constraints in the model.

        Returns
        -------
        dict[str, pd.DataFrame]
            Dictionary mapping constraint names to their dual DataFrames

        Examples
        --------
        >>> res = solve(model, duals=True)
        >>> all_duals = res.get_all_duals()
        >>> for constraint_name, duals_df in all_duals.items():
        ...     print(f"{constraint_name}: {len(duals_df)} duals")
        """
        if not hasattr(self, "model"):
            raise RuntimeError("Model not stored in result. Cannot extract duals.")

        model = self.model
        duals_dict = {}

        for attr_name in dir(model):
            attr = getattr(model, attr_name)
            if isinstance(attr, pyo.Constraint) and len(attr) > 0:
                duals_df = get_constraint_duals_tidy(attr, model)
                if not duals_df.empty:
                    duals_dict[attr_name] = duals_df

        return duals_dict


# ============================================================================
# Variable Extraction Functions
# ============================================================================


def get_values(var: pyo.Var) -> pd.DataFrame:
    """Extract variable values; per-phase variables get one column per phase."""
    df = get_values_tidy(var)
    if var.local_name == "u_reg" or df.empty or "phase" not in df.columns:
        return df
    if {"fb", "tb", "from_name", "to_name"}.issubset(df.columns):
        index_cols = ["fb", "tb", "from_name", "to_name", "t"]
    elif "device_name" in df.columns:
        index_cols = DEVICE_KEYS
    else:
        index_cols = ["id", "name", "t"]
    df = df.pivot(index=index_cols, columns="phase", values="value").reset_index()
    df.columns.name = None
    return df


def get_values_tidy(var: pyo.Var) -> pd.DataFrame:
    """Extract variable values in tidy format, handling different dimensionalities."""
    model = var.model()
    if var.local_name == "u_reg":
        return _u_reg_values(var)
    map_name = _DEVICE_BUS_MAPS.get(var.local_name)
    if map_name is not None and hasattr(model, map_name):
        return _device_values(var, getattr(model, map_name))
    if var.name == "v2":
        return pd.DataFrame(
            data=[
                [_id, model.name_map[_id], t, _ph, sqrt(_val)]
                for (_id, _ph, t), _val in var.extract_values().items()
            ],
            columns=["id", "name", "t", "phase", "value"],
        )
    if var.dim() == 2:
        return pd.DataFrame(
            data=[
                [_id, model.name_map[_id], t, "value", _val]
                for (_id, t), _val in var.extract_values().items()
            ],
            columns=["id", "name", "t", "phase", "value"],
        )
    if var.dim() == 3:
        return pd.DataFrame(
            data=[
                [_id, model.name_map[_id], t, _ph, _val]
                for (_id, _ph, t), _val in var.extract_values().items()
            ],
            columns=["id", "name", "t", "phase", "value"],
        )
    if var.dim() == 4:
        return pd.DataFrame(
            data=[
                [fb, tb, model.name_map[fb], model.name_map[tb], t, _ph, _val]
                for (fb, tb, _ph, t), _val in var.extract_values().items()
            ],
            columns=["fb", "tb", "from_name", "to_name", "t", "phase", "value"],
        )
    return pd.DataFrame(columns=["id", "name", "t", "phase", "value"])


def _device_values(var: pyo.Var, bus_by_device: dict) -> pd.DataFrame:
    """Device variable ``[device, t]`` or ``[device, phase, t]`` in tidy format.

    Device totals have a ``value`` column only; per-phase values also a ``phase``.
    """
    name_map = var.model().name_map
    rows = []
    for (device, *phase, time), value in var.extract_values().items():
        bus = bus_by_device[device]
        rows.append([device, bus, name_map[bus], time, *phase, value])
    phase_column = ["phase"] if var.dim() == 3 else []
    return pd.DataFrame(rows, columns=[*DEVICE_KEYS, *phase_column, "value"])


def _u_reg_values(var: pyo.Var) -> pd.DataFrame:
    """Tap binaries ``u_reg[device, tap, t]`` with the regulated branch."""
    model = var.model()
    rows = []
    for (device, tap, time), value in var.extract_values().items():
        fb, tb = model.reg_branch_by_device[device]
        rows.append(
            [device, fb, tb, model.name_map[fb], model.name_map[tb], time, tap, value]
        )
    return pd.DataFrame(rows, columns=[*REG_KEYS, "tap", "value"])


def get_reg_taps(u_reg: pd.DataFrame, model) -> pd.DataFrame:
    """One row per regulator and time step with its tap relative to neutral."""
    taps = u_reg.loc[u_reg.value >= 0.9].drop(columns="value").reset_index(drop=True)
    taps["tap"] -= max(model.tap_set) // 2
    if taps.duplicated(["device_name", "t"]).any():
        raise ValueError("u_reg selects more than one tap for a regulator")
    return taps


def get_voltages(var: pyo.Var) -> pd.DataFrame:
    """Voltage magnitudes from the squared-voltage variable ``v2``.

    Returns columns ``id, name, t`` and one column per phase.
    """
    name_map = var.model().name_map
    v = pd.DataFrame(
        data=[
            [_id, name_map[_id], t, _ph, sqrt(_val)]
            for (_id, _ph, t), _val in var.extract_values().items()
        ],
        columns=["id", "name", "t", "phase", "value"],
    )
    v = v.pivot(
        index=["id", "name", "t"], columns="phase", values="value"
    ).reset_index()
    v.columns.name = None
    return v


# ============================================================================
# Device frames and setpoints
# ============================================================================


def device_results(result) -> dict[str, pd.DataFrame]:
    """One frame per device table, a row per device and time step.

    Columns: ``device_name, type`` and the bus ``id, name`` (regulators: the
    branch), ``t``, then

    * gen_data, pv_data: ``p, q`` (device totals);
    * bat_data: ``p, q, p_charge, p_discharge, soc``;
    * cap_data: ``u`` (switch state; the fixed case status without
      ``control_capacitors``) and ``q`` (total over the phases);
    * reg_data: ``tap`` (only when taps are controlled);
    * load_data: ``p, q`` (totals over the phases).

    Tables without devices are left out.
    """
    values = {
        "gen_data": {"p": "p_gen", "q": "q_gen"},
        "pv_data": {"p": "p_pv", "q": "q_pv"},
        "bat_data": {
            "p": "p_bat",
            "q": "q_bat",
            "p_charge": "p_charge",
            "p_discharge": "p_discharge",
            "soc": "soc",
        },
        "cap_data": {"q": "q_cap"},
        "load_data": {"p": "p_load", "q": "q_load"},
    }
    frames = {}
    for table, columns in values.items():
        parts = {
            column: _device_totals(getattr(result, variable))
            for column, variable in columns.items()
            if getattr(result, variable, None) is not None
        }
        if not parts or next(iter(parts.values())).empty:
            continue
        frames[table] = _merge_columns(parts, DEVICE_KEYS)
    if "cap_data" in frames:
        frames["cap_data"] = _with_cap_state(frames["cap_data"], result)
    if getattr(result, "reg_taps", None) is not None and not result.reg_taps.empty:
        frames["reg_data"] = result.reg_taps.copy()
    for table, frame in frames.items():
        frame.insert(1, "type", DEVICE_TABLES[table][1])
    return frames


def _device_totals(frame: pd.DataFrame) -> pd.DataFrame:
    """``device_name, id, name, t, value``; per-phase frames are summed over phases."""
    if "value" in frame.columns:
        return frame[[*DEVICE_KEYS, "value"]]
    phases = [ph for ph in PHASES if ph in frame.columns]
    totals = frame[DEVICE_KEYS].copy()
    totals["value"] = frame[phases].sum(axis=1, min_count=1)
    return totals


def _merge_columns(parts: dict[str, pd.DataFrame], keys: list[str]) -> pd.DataFrame:
    """Merge frames with a ``value`` column into one frame, one column per part."""
    merged = None
    for column, frame in parts.items():
        frame = frame.rename(columns={"value": column})
        merged = frame if merged is None else merged.merge(frame, on=keys, validate="1:1")
    return merged.reset_index(drop=True)


def _with_cap_state(caps: pd.DataFrame, result) -> pd.DataFrame:
    """Add the 0/1 switch state ``u`` of each capacitor."""
    u_cap = getattr(result, "u_cap", None)
    if u_cap is None:
        status = {d: pyo.value(result.model.cap_status[d]) for d in result.model.cap_device_set}
        u = caps["device_name"].map(status)
    else:
        u = caps[DEVICE_KEYS].merge(u_cap, on=DEVICE_KEYS, how="left")["value"]
    caps.insert(len(DEVICE_KEYS), "u", u.round().astype(int).to_numpy())
    return caps


def result_setpoints(result: PyoResult, t: int) -> dict[str, pd.DataFrame]:
    """Device setpoints at time step ``t``, for ``to_fbs_case`` and ``gad_case_to_dss``.

    Returns a dict keyed by ``"gen_data"``, ``"pv_data"``, ``"bat_data"`` (columns
    ``p, q``), ``"cap_data"`` (``u``) and ``"reg_data"`` (``tap``, only when taps
    are controlled), each indexed by ``device_name``. Tables without devices are
    left out.

    Example: ``to_fbs_case(gad_case, t, result_setpoints(result, t))``.
    """
    if t not in result.model.time_set:
        raise ValueError(
            f"time step {t} is not in the result (time steps "
            f"{list(result.model.time_set)})"
        )
    setpoints = {}
    for table, columns in SETPOINT_COLUMNS.items():
        frame = result.devices.get(table)
        if frame is None:
            continue
        at_t = frame.loc[frame.t == t].set_index("device_name")
        setpoints[table] = at_t[columns].copy()
    return setpoints


# ============================================================================
# Dual Extraction Functions
# ============================================================================


def _constraint_bus_map(constraint: pyo.Constraint, model) -> dict | None:
    """device_name -> bus id for device constraints, None for other constraints."""
    for prefixes, map_name in _DEVICE_CONSTRAINT_MAPS:
        if constraint.local_name.startswith(prefixes):
            return getattr(model, map_name, None)
    return None


def get_constraint_duals_tidy(
    constraint: pyo.Constraint, model: pyo.ConcreteModel | LindistModelProtocol
) -> pd.DataFrame:
    """Extract dual variables from a constraint and return as a tidy DataFrame.

    Automatically detects constraint dimensionality and returns appropriately
    formatted DataFrame.

    Device constraints indexed by (device, t) or (device, phase, t):
        Returns columns: device_name, id, name, t, [phase,] dual

    For 3-phase constraints indexed by (_id, phase, t):
        Returns columns: id, name, t, phase, dual

    For 2-phase constraints indexed by (_id, t):
        Returns columns: id, name, t, dual

    Parameters
    ----------
    constraint : pyo.Constraint
        The constraint object to extract duals from
    model : pyo.ConcreteModel
        The Pyomo model (must have dual suffix and name_map)

    Returns
    -------
    pd.DataFrame
        Tidy DataFrame with dual values, or empty DataFrame if no duals found

    Notes
    -----
    Dual sign convention: For equality constraints g(x)=0, the dual is the
    Lagrange multiplier. Sign interpretation depends on solver and formulation.
    """
    if not hasattr(model, "dual"):
        return pd.DataFrame()

    if len(constraint) == 0:
        return pd.DataFrame()

    first_idx = next(iter(constraint))

    bus_by_device = _constraint_bus_map(constraint, model)
    if (
        bus_by_device is not None
        and isinstance(first_idx, tuple)
        and len(first_idx) in (2, 3)
    ):
        data = []
        for (device, *phase, time), entry in constraint.items():
            dual_value = model.dual.get(entry)
            if dual_value is not None:
                bus = bus_by_device[device]
                data.append([device, bus, model.name_map[bus], time, *phase, dual_value])
        phase_column = ["phase"] if len(first_idx) == 3 else []
        return pd.DataFrame(data, columns=[*DEVICE_KEYS, *phase_column, "dual"])

    # 3D constraint: either (_id, phase, t) or (fb, tb, phase)
    if isinstance(first_idx, tuple) and len(first_idx) == 3:
        data = []
        for idx, _ in constraint.items():
            dual_val = model.dual[constraint[idx]]
            if dual_val is None:
                continue
            # Bus-phase-time pattern
            if isinstance(idx[1], str):
                _id, _ph, t = idx
                name = model.name_map.get(_id, _id)
                data.append([_id, name, t, _ph, dual_val])
            # Branch-phase pattern (fb, tb, ph)
            else:
                fb, tb, _ph = idx
                data.append(
                    [
                        fb,
                        tb,
                        model.name_map.get(fb, fb),
                        model.name_map.get(tb, tb),
                        _ph,
                        dual_val,
                    ]
                )

        if data:
            if isinstance(first_idx[1], str):
                return pd.DataFrame(data, columns=["id", "name", "t", "phase", "dual"])
            return pd.DataFrame(
                data,
                columns=["fb", "tb", "from_name", "to_name", "phase", "dual"],
            )

    # 4D branch-phase-time constraints: (fb, tb, phase, t)
    elif isinstance(first_idx, tuple) and len(first_idx) == 4:
        data = []
        for (fb, tb, _ph, t), _ in constraint.items():
            dual_val = model.dual[constraint[fb, tb, _ph, t]]
            if dual_val is not None:
                data.append(
                    [
                        fb,
                        tb,
                        model.name_map.get(fb, fb),
                        model.name_map.get(tb, tb),
                        t,
                        _ph,
                        dual_val,
                    ]
                )

        if data:
            return pd.DataFrame(
                data,
                columns=["fb", "tb", "from_name", "to_name", "t", "phase", "dual"],
            )

    # 2-phase constraint: (_id, t)
    elif isinstance(first_idx, tuple) and len(first_idx) == 2:
        data = []
        for (_id, t), _ in constraint.items():
            dual_val = model.dual[constraint[_id, t]]
            if dual_val is not None:
                name = model.name_map.get(_id, _id)
                data.append([_id, name, t, dual_val])

        if data:
            return pd.DataFrame(data, columns=["id", "name", "t", "dual"])

    return pd.DataFrame()


def get_constraint_duals_pivoted(
    constraint: pyo.Constraint, model: pyo.ConcreteModel | LindistModelProtocol
) -> pd.DataFrame:
    """Extract dual variables from a 3-phase constraint and pivot to a/b/c columns.

    Parameters
    ----------
    constraint : pyo.Constraint
        The constraint object (must be 3-phase indexed by (_id, phase, t))
    model : pyo.ConcreteModel
        The Pyomo model

    Returns
    -------
    pd.DataFrame
        Pivoted DataFrame with columns: id, name, t, a, b, c
    """
    df = get_constraint_duals_tidy(constraint, model)

    if df.empty or "phase" not in df.columns:
        return df

    index = ["id", "name", "t"]
    if "device_name" in df.columns:
        index.insert(0, "device_name")
    df_pivoted = df.pivot(index=index, columns="phase", values="dual").reset_index()
    df_pivoted.columns.name = None
    return df_pivoted
