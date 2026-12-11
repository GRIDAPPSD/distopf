from collections.abc import Callable

from distopf.gad_models.common.protocol import LindistModelProtocol
import pyomo.environ as pyo
from numpy import sqrt

sqrt2 = sqrt(2)

# Generators and PV share the injector components, keyed by these prefixes.
INJECTOR_PREFIXES = ("gen", "pv")


def injector_devices(model: LindistModelProtocol):
    """(prefix, device) of every generator and PV system in the model."""
    for prefix in INJECTOR_PREFIXES:
        for device in getattr(model, f"{prefix}_device_set", ()):
            yield prefix, device


def _p(model, prefix: str):
    return getattr(model, f"p_{prefix}")


def _q(model, prefix: str):
    return getattr(model, f"q_{prefix}")


def _param(model, prefix: str, name: str):
    return getattr(model, f"{prefix}_{name}")


# ============ Primary Objective Functions =============================================
# ======================================================================================


def none_rule(model: LindistModelProtocol):
    """Trivial objective function that returns 0."""
    return 0


def loss_objective_rule(model: LindistModelProtocol):
    """
    Calculate total system losses using the resistance parameters.

    For each branch-phase combination, calculates (P^2 + Q^2) * R.
    This is a quadratic objective requiring a QP or NLP solver.

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model

    Returns
    -------
    Pyomo expression for total losses
    """
    total_loss = 0
    for fb, tb, ph in model.branch_phase_set:
        for t in model.time_set:
            total_loss += (model.p_flow[fb, tb, ph, t] ** 2) * model.r[fb, tb, ph + ph]
            total_loss += (model.q_flow[fb, tb, ph, t] ** 2) * model.r[fb, tb, ph + ph]
    return total_loss

def loss_objective_i2r_rule(model: LindistModelProtocol):
    """
    Calculate total system losses based on branch currents using I^2*R.

    For each branch-phase combination, calculates l_flow * R.
    This is a linear objective.

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model

    Returns
    -------
    Pyomo expression for total losses based on current
    """
    if not hasattr(model, "l_flow"):
        raise AttributeError("Model does not have l_flow attribute required for I^2*R loss calculation.")
    total_loss = 0
    for fb, tb, ph in model.branch_phase_set:
        for t in model.time_set:
            total_loss += model.l_flow[fb, tb, ph + ph, t] * model.r[fb, tb, ph + ph]
    return total_loss


def loss_objective_auto_rule(model: LindistModelProtocol):
    """I^2*R loss if the model has l_flow, otherwise (P^2 + Q^2)*R."""
    if hasattr(model, "l_flow"):
        return loss_objective_i2r_rule(model)
    return loss_objective_rule(model)


def substation_power_objective_rule(model: LindistModelProtocol):
    """
    Minimize total active power imported from the substation (swing bus).

    Sums active power flow on all branches originating from swing buses.
    This is a linear objective.

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model

    Returns
    -------
    Pyomo expression for total substation power
    """
    total_power = 0
    for fb, tb, ph in model.branch_phase_set:
        for t in model.time_set:
            if fb in model.swing_bus_set:
                total_power += model.p_flow[fb, tb, ph, t]
    return total_power


def voltage_deviation_objective_rule(model: LindistModelProtocol):
    """
    Minimize voltage deviation from nominal (1.0 p.u.).

    Uses squared voltage magnitude: sum((v^2 - 1)^2).
    This is a quadratic objective.

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model

    Returns
    -------
    Pyomo expression for total voltage deviation
    """
    total_deviation = 0
    for _id, ph in model.bus_phase_set:
        for t in model.time_set:
            total_deviation += (model.v2[_id, ph, t] - 1.0) ** 2
    return total_deviation


def voltage_min_objective_rule(model: LindistModelProtocol):
    """
    Minimize the mean squared voltage magnitude: min mean(v2).

    Uses the model's v2 variable (voltage squared), so the objective is linear.

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model

    Returns
    -------
    Pyomo expression for the mean of v2 over all buses, phases and time steps
    """
    total_voltage = 0
    for _id, ph in model.bus_phase_set:
        for t in model.time_set:
            total_voltage += model.v2[_id, ph, t]
    return total_voltage / (len(model.bus_phase_set) * len(model.time_set))


def generation_curtailment_objective_rule(model: LindistModelProtocol):
    """
    Minimize total generation curtailment of generators and PV.

    Penalizes difference between available generation and actual output
    (``X_p_available - p_X`` per device), normalized by total available
    generation (value in [0, 1]). This is a linear objective.

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model

    Returns
    -------
    Pyomo expression for total curtailment
    """
    total_curtailment = 0
    total_available = 0
    for prefix, device in injector_devices(model):
        available = _param(model, prefix, "p_available")
        for t in model.time_set:
            total_available += pyo.value(available[device, t])
            total_curtailment += available[device, t] - _p(model, prefix)[device, t]
    if total_available <= 0:
        return 0
    return total_curtailment / total_available


def cost_minimization_rule(m):
    """Minimize energy procurement cost from swing bus plus generation cost."""
    total_cost = 0
    for fb, tb, ph in m.branch_phase_set:
        for t in m.time_set:
            if fb in m.swing_bus_set:
                total_cost += m.p_flow[fb, tb, ph, t] * m.price[t] * m.delta_t
    return total_cost + gen_cost_rule(m)


def substation_cost_objective_rule(model: LindistModelProtocol):
    """
    Minimize total cost of buying energy from the transmission system by
    using the schedule_price and substation load.
    """
    total_cost = 0
    for fb, tb, ph in model.branch_phase_set:
        for t in model.time_set:
            if fb in model.swing_bus_set:
                total_cost += model.p_flow[fb, tb, ph, t] * model.schedule_price[t]
    return total_cost


def gen_cost_rule(model: LindistModelProtocol):
    """Generation cost ``p_X * X_cost * delta_t`` of every generator and PV system."""
    generation_cost = 0
    for prefix, device in injector_devices(model):
        cost = _param(model, prefix, "cost")[device]
        for t in model.time_set:
            generation_cost += _p(model, prefix)[device, t] * cost * model.delta_t
    return generation_cost


def total_cost_rule(model: LindistModelProtocol):
    return gen_cost_rule(model) + substation_cost_objective_rule(model)


def generation_cost_with_substation_quadratic_penalty_objective_rule(
    model: LindistModelProtocol,
    substation_penalty_weight: float = 1e6,
):
    """
    Minimize generation cost plus a quadratic penalty on substation load.

    Generation cost is :func:`gen_cost_rule`. The substation term penalizes
    nonzero active power exchange at the swing bus by summing squared
    substation active power flows across phases/time.

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model.
    substation_penalty_weight : float
        Weight for the quadratic substation load penalty.

    Returns
    -------
    Pyomo expression for total generation cost + substation penalty.
    """
    substation_penalty = 0
    for fb, tb, ph in model.branch_phase_set:
        for t in model.time_set:
            if fb in model.swing_bus_set:
                substation_penalty += model.p_flow[fb, tb, ph, t] ** 2

    return gen_cost_rule(model) + substation_penalty_weight * substation_penalty


def demand_charge_objective_rule(model: LindistModelProtocol):
    """
    Minimize demand charge based on peak substation power.

    Penalizes the maximum active power flow from the substation across all time
    steps and phases. The maximum is modeled with an epigraph variable
    ``peak_substation_power`` and constraints ``peak_substation_power >= p_flow``,
    which are added to the model the first time this rule runs.

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model

    Returns
    -------
    Pyomo expression for demand charge based on peak substation power
    """
    if not hasattr(model, "demand_charge"):
        return 0
    swing_flows = [
        (fb, tb, ph, t)
        for fb, tb, ph in model.branch_phase_set
        if fb in model.swing_bus_set
        for t in model.time_set
    ]
    if not swing_flows:
        return 0
    if not hasattr(model, "peak_substation_power"):
        model.peak_substation_power = pyo.Var()
        model.peak_substation_power_constraint = pyo.Constraint(
            swing_flows,
            rule=lambda m, fb, tb, ph, t: m.peak_substation_power
            >= m.p_flow[fb, tb, ph, t],
        )
    return model.peak_substation_power * model.demand_charge


# Combined energy and demand charge minimization objective
def combined_energy_and_demand_charge_objective_rule(model: LindistModelProtocol):
    """
    Minimize total energy cost plus demand charge.

    Returns
    -------
    Pyomo expression for total cost (energy + demand charge)
    """
    return substation_cost_objective_rule(model) + demand_charge_objective_rule(model)


# ============ Penalty Functions for Soft Constraints ==================================
# ======================================================================================
#
# These penalty functions use quadratic penalties on constraint violations.
# They require a nonlinear solver (e.g., IPOPT) since they use max() or
# squared terms. The penalties are one-sided: only violations are penalized,
# not feasible values.
#
# For use with LP/MILP solvers, use slack variable formulations instead.
# ======================================================================================


def voltage_violation_penalty(model: LindistModelProtocol, weight: float = 1e3):
    """
    Quadratic penalty for voltage limit violations.

    Penalizes:
        - Undervoltage: (v_min^2 - v2)^2 when v2 < v_min^2
        - Overvoltage: (v2 - v_max^2)^2 when v2 > v_max^2

    Uses smooth approximation with max(0, x)^2.

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model
    weight : float
        Penalty weight (default: 1e3)

    Returns
    -------
    Pyomo expression for voltage violation penalty

    Notes
    -----
    Requires nonlinear solver due to max() operation.
    """
    penalty = 0
    for _id, ph in model.bus_phase_set:
        v2_min = pyo.value(model.v_min[_id, ph]) ** 2
        v2_max = pyo.value(model.v_max[_id, ph]) ** 2
        for t in model.time_set:
            # Undervoltage violation (positive when v2 < v2_min)
            undervoltage = v2_min - model.v2[_id, ph, t]
            # Overvoltage violation (positive when v2 > v2_max)
            overvoltage = model.v2[_id, ph, t] - v2_max
            # Penalize only positive violations using max(0, x)^2
            # Pyomo handles max() in nonlinear models
            penalty += pyo.sqrt(undervoltage**2 + 1e-8) + undervoltage
            penalty += pyo.sqrt(overvoltage**2 + 1e-8) + overvoltage
    # Scale by 0.5 since we're using smooth approximation of max(0,x)
    return weight * 0.5 * penalty


def voltage_violation_penalty_quadratic(
    model: LindistModelProtocol, weight: float = 1e3
):
    """
    Quadratic penalty for voltage limit violations using exterior penalty.

    Penalizes squared distance from feasible region:
        weight * sum( (v2 - v2_min)^2 * I(v2 < v2_min) + (v2 - v2_max)^2 * I(v2 > v2_max) )

    Approximated as: weight * sum( (v2 - clamp(v2, v2_min, v2_max))^2 )

    For simplicity, this version penalizes the full expression and relies on
    the optimizer to find solutions where violations are zero.

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model
    weight : float
        Penalty weight (default: 1e3)

    Returns
    -------
    Pyomo expression for voltage violation penalty
    """
    penalty = 0
    for _id, ph in model.bus_phase_set:
        v2_min = pyo.value(model.v_min[_id, ph]) ** 2
        v2_max = pyo.value(model.v_max[_id, ph]) ** 2
        v2_mid = (v2_min + v2_max) / 2
        v2_range = (v2_max - v2_min) / 2
        for t in model.time_set:
            # Penalize deviation from midpoint, scaled by range
            # This creates a soft preference for mid-range voltages
            # with increasing penalty as limits are approached
            normalized_dev = (model.v2[_id, ph, t] - v2_mid) / v2_range
            penalty += normalized_dev**2
    return weight * penalty


def thermal_violation_penalty(model: LindistModelProtocol, weight: float = 1e3):
    """
    Quadratic penalty for branch thermal limit violations.

    Penalizes: (P^2 + Q^2 - S_max^2) when P^2 + Q^2 > S_max^2

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model
    weight : float
        Penalty weight (default: 1e3)

    Returns
    -------
    Pyomo expression for thermal violation penalty

    Notes
    -----
    Returns 0 if model has no thermal limits defined.
    Requires nonlinear solver.
    """
    if not hasattr(model, "s_branch_max"):
        return 0

    penalty = 0
    for fb, tb, ph in model.branch_phase_set:
        if (fb, tb, ph) not in model.s_branch_max:
            continue
        s_max_val = pyo.value(model.s_branch_max[fb, tb, ph])
        if s_max_val is None or s_max_val <= 0:
            continue
        s_max_sq = s_max_val**2
        for t in model.time_set:
            # Apparent power squared
            s_sq = model.p_flow[fb, tb, ph, t] ** 2 + model.q_flow[fb, tb, ph, t] ** 2
            # Violation (positive when over limit)
            violation = s_sq - s_max_sq
            # Smooth max(0, x) approximation: (x + sqrt(x^2 + eps)) / 2
            penalty += pyo.sqrt(violation**2 + 1e-8) + violation
    return weight * 0.5 * penalty


def generator_violation_penalty(model: LindistModelProtocol, weight: float = 1e3):
    """
    Quadratic penalty for generator apparent power limit violations.

    Penalizes: (P^2 + Q^2 - S_rated^2) when P^2 + Q^2 > S_rated^2

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model
    weight : float
        Penalty weight (default: 1e3)

    Returns
    -------
    Pyomo expression for generator violation penalty

    Notes
    -----
    Returns 0 if model has no generators or PV systems.
    Requires nonlinear solver.
    """
    penalty = 0
    for prefix, device in injector_devices(model):
        s_rated_sq = pyo.value(_param(model, prefix, "s_max")[device]) ** 2
        for t in model.time_set:
            s_sq = _p(model, prefix)[device, t] ** 2 + _q(model, prefix)[device, t] ** 2
            violation = s_sq - s_rated_sq
            penalty += pyo.sqrt(violation**2 + 1e-8) + violation
    return weight * 0.5 * penalty


def battery_violation_penalty(model: LindistModelProtocol, weight: float = 1e3):
    """
    Quadratic penalty for battery apparent power limit violations.

    Penalizes: (P^2 + Q^2 - S_rated^2) when P^2 + Q^2 > S_rated^2

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model
    weight : float
        Penalty weight (default: 1e3)

    Returns
    -------
    Pyomo expression for battery violation penalty

    Notes
    -----
    Returns 0 if model has no batteries.
    Requires nonlinear solver.
    """
    if len(getattr(model, "bat_set", ())) == 0:
        return 0

    penalty = 0
    for device in model.bat_set:
        s_rated_sq = pyo.value(model.s_bat_rated[device]) ** 2
        for t in model.time_set:
            s_sq = model.p_bat[device, t] ** 2 + model.q_bat[device, t] ** 2
            violation = s_sq - s_rated_sq
            penalty += pyo.sqrt(violation**2 + 1e-8) + violation
    return weight * 0.5 * penalty


def soc_violation_penalty(model: LindistModelProtocol, weight: float = 1e3):
    """
    Quadratic penalty for battery state of charge limit violations.

    Penalizes:
        - Under SOC: (soc_min - soc)^2 when soc < soc_min
        - Over SOC: (soc - soc_max)^2 when soc > soc_max

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model
    weight : float
        Penalty weight (default: 1e3)

    Returns
    -------
    Pyomo expression for SOC violation penalty

    Notes
    -----
    Returns 0 if model has no batteries.
    Requires nonlinear solver.
    """
    if len(model.bat_set) == 0:
        return 0

    penalty = 0
    for _id in model.bat_set:
        soc_min = pyo.value(model.soc_min[_id])
        soc_max = pyo.value(model.soc_max[_id])
        for t in model.time_set:
            under_soc = soc_min - model.soc[_id, t]
            over_soc = model.soc[_id, t] - soc_max
            penalty += pyo.sqrt(under_soc**2 + 1e-8) + under_soc
            penalty += pyo.sqrt(over_soc**2 + 1e-8) + over_soc
    return weight * 0.5 * penalty


# ============ Combined Objective Factories ============================================
# ======================================================================================


def create_penalized_objective(
    primary_objective_rule,
    voltage_weight: float | None = None,
    thermal_weight: float | None = None,
    generator_weight: float | None = None,
    battery_weight: float | None = None,
    soc_weight: float | None = None,
):
    """
    Create a penalized objective combining a primary objective with soft constraints.

    Set weight to 0 to disable a particular penalty.

    Parameters
    ----------
    primary_objective_rule : callable
        Function that takes model and returns primary objective expression
    voltage_weight : float
        Weight for voltage violation penalty (default: 0, disabled)
    thermal_weight : float
        Weight for thermal violation penalty (default: 0, disabled)
    generator_weight : float
        Weight for generator limit violation penalty (default: 0, disabled)
    battery_weight : float
        Weight for battery limit violation penalty (default: 0, disabled)
    soc_weight : float
        Weight for SOC violation penalty (default: 0, disabled)

    Returns
    -------
    pyo.Objective
        Pyomo objective ready to attach to model

    Examples
    --------
    >>> obj = create_penalized_objective(
    ...     loss_objective_rule,
    ...     voltage_weight=1e4,
    ...     thermal_weight=1e3,
    ... )
    >>> model.objective = obj
    """

    def objective_rule(m):
        obj = primary_objective_rule(m)
        if voltage_weight is not None:
            obj += voltage_violation_penalty(m, voltage_weight)
        if thermal_weight is not None:
            obj += thermal_violation_penalty(m, thermal_weight)
        if generator_weight is not None:
            obj += generator_violation_penalty(m, generator_weight)
        if battery_weight is not None:
            obj += battery_violation_penalty(m, battery_weight)
        if soc_weight is not None:
            obj += soc_violation_penalty(m, soc_weight)
        return obj

    return pyo.Objective(rule=objective_rule, sense=pyo.minimize)


# ============ Penalty Functions for ADMM ==============================================
# ======================================================================================
def admm_v_up_penalty(m, rho: float = 1.0):
    """Quadratic penalty on this area's upstream voltage.

    Compares v2 at the swing bus to (v_swing_target)^2 loaded from the
    schedule v_a/v_b/v_c columns.
    """
    if not hasattr(m, "swing_phase_set"):
        return 0

    penalty = 0
    for _id, ph in m.swing_phase_set:
        for t in m.time_set:
            v_target_sq = m.v_swing[_id, ph, t] ** 2
            penalty += (m.v2[_id, ph, t] - v_target_sq) ** 2

    return 0.5 * rho * penalty


def admm_s_up_penalty(m, rho: float = 1.0):
    """Quadratic penalty on this area's total upstream power.

    For each swing bus and phase, sums P (and Q) flows on all branches
    leaving the swing bus and compares the total to the target stored in
    the schedule under '<parent>.<phase>.p' and '<parent>.<phase>.q'.
    """
    # Group outgoing swing-bus branches by (swing_bus, phase).
    swing_branches: dict[tuple[int, str], list[tuple[int, int]]] = {}
    for fb, tb, ph in m.branch_phase_set:
        if fb not in m.swing_bus_set:
            continue
        swing_branches.setdefault((fb, ph), []).append((fb, tb))

    penalty = 0
    for (fb, ph), branches in swing_branches.items():
        area_name = m.name_map[fb]
        p_param = getattr(m, f"schedule_{area_name}.{ph}.p", None)
        q_param = getattr(m, f"schedule_{area_name}.{ph}.q", None)
        if p_param is None or q_param is None:
            continue

        for t in m.time_set:
            p_total = sum(m.p_flow[f, tt, ph, t] for f, tt in branches)
            q_total = sum(m.q_flow[f, tt, ph, t] for f, tt in branches)
            penalty += (p_total - p_param[t]) ** 2
            penalty += (q_total - q_param[t]) ** 2

    return 0.5 * rho * penalty


def admm_v_down_penalty(m, rho: float = 1.0):
    """Quadratic penalty on this area's downstream (child) voltages.

    Applies to dummy child buses whose voltage targets are stored in
    schedule columns '<child>.<phase>.v'.
    """
    penalty = 0

    for _id, ph in m.bus_phase_set:
        area_name = m.name_map[_id]
        v_param = getattr(m, f"schedule_{area_name}.{ph}.v", None)
        if v_param is None:
            continue

        for t in m.time_set:
            v_target_sq = v_param[t] ** 2
            penalty += (m.v2[_id, ph, t] - v_target_sq) ** 2

    return 0.5 * rho * penalty


def admm_s_down_penalty(m, rho: float = 1.0):
    """Quadratic penalty on this area's downstream (child) power.

    Applies to loads at dummy child buses whose P and Q targets are stored
    in schedule columns '<child>.<phase>.p' and '<child>.<phase>.q'. The
    bus-phase load is the sum of the load devices on that bus-phase.
    """
    penalty = 0

    for _id, ph in m.bus_phase_set:
        if _id in m.swing_bus_set:
            continue
        area_name = m.name_map[_id]
        p_param = getattr(m, f"schedule_{area_name}.{ph}.p", None)
        q_param = getattr(m, f"schedule_{area_name}.{ph}.q", None)
        if p_param is None or q_param is None:
            continue
        devices = m.load_devices_by_bus_phase.get((_id, ph), [])

        for t in m.time_set:
            p_load = sum(m.p_load[device, ph, t] for device in devices)
            q_load = sum(m.q_load[device, ph, t] for device in devices)
            penalty += (p_load - p_param[t]) ** 2
            penalty += (q_load - q_param[t]) ** 2

    return 0.5 * rho * penalty


# ============ Convenience Functions ===================================================
# ======================================================================================


def set_objective(
    model: LindistModelProtocol, objective: pyo.Objective | Callable
) -> None:
    """
    Set the objective on a model, removing any existing objective first.

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model
    objective : pyo.Objective | Callable
        Objective to set. Can be a Pyomo Objective or a callable that returns an expression.
    """
    if hasattr(model, "objective"):
        model.del_component("objective")
    if not isinstance(objective, pyo.Objective):
        objective = pyo.Objective(rule=objective, sense=pyo.minimize)
    model.objective = objective


def add_loss_objective(model: LindistModelProtocol) -> None:
    """Add loss minimization objective to model."""
    set_objective(model, pyo.Objective(rule=loss_objective_rule, sense=pyo.minimize))


def add_substation_power_objective(model: LindistModelProtocol) -> None:
    """Add substation power minimization objective to model."""
    set_objective(
        model, pyo.Objective(rule=substation_power_objective_rule, sense=pyo.minimize)
    )


def add_voltage_deviation_objective(model: LindistModelProtocol) -> None:
    """Add voltage deviation minimization objective to model."""
    set_objective(
        model, pyo.Objective(rule=voltage_deviation_objective_rule, sense=pyo.minimize)
    )


def add_generation_cost_with_substation_quadratic_penalty_objective(
    model: LindistModelProtocol,
    substation_penalty_weight: float = 1.0,
) -> None:
    """Add generation-cost + quadratic substation-load penalty objective."""
    set_objective(
        model,
        pyo.Objective(
            rule=lambda m: generation_cost_with_substation_quadratic_penalty_objective_rule(
                m,
                substation_penalty_weight=substation_penalty_weight,
            ),
            sense=pyo.minimize,
        ),
    )


def add_penalized_loss_objective(
    model: LindistModelProtocol,
    voltage_weight: float = 1e3,
    thermal_weight: float = 1e3,
    generator_weight: float = 1e3,
    battery_weight: float = 1e3,
    soc_weight: float = 1e3,
) -> None:
    """
    Add loss minimization objective with soft constraint penalties.

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model
    voltage_weight : float
        Weight for voltage violation penalty (default: 1e3)
    thermal_weight : float
        Weight for thermal violation penalty (default: 1e3)
    generator_weight : float
        Weight for generator limit violation penalty (default: 1e3)
    battery_weight : float
        Weight for battery limit violation penalty (default: 1e3)
    soc_weight : float
        Weight for SOC violation penalty (default: 1e3)
    """
    obj = create_penalized_objective(
        loss_objective_rule,
        voltage_weight=voltage_weight,
        thermal_weight=thermal_weight,
        generator_weight=generator_weight,
        battery_weight=battery_weight,
        soc_weight=soc_weight,
    )
    set_objective(model, obj)


def add_penalized_substation_power_objective(
    model: LindistModelProtocol,
    voltage_weight: float = 1e3,
    thermal_weight: float = 1e3,
    generator_weight: float = 1e3,
    battery_weight: float = 1e3,
    soc_weight: float = 1e3,
) -> None:
    """
    Add substation power minimization objective with soft constraint penalties.

    Parameters
    ----------
    model : LindistModelProtocol
        Pyomo model
    voltage_weight : float
        Weight for voltage violation penalty (default: 1e3)
    thermal_weight : float
        Weight for thermal violation penalty (default: 1e3)
    generator_weight : float
        Weight for generator limit violation penalty (default: 1e3)
    battery_weight : float
        Weight for battery limit violation penalty (default: 1e3)
    soc_weight : float
        Weight for SOC violation penalty (default: 1e3)
    """
    obj = create_penalized_objective(
        substation_power_objective_rule,
        voltage_weight=voltage_weight,
        thermal_weight=thermal_weight,
        generator_weight=generator_weight,
        battery_weight=battery_weight,
        soc_weight=soc_weight,
    )
    set_objective(model, obj)


def voltage_slack_penalty(m, weight=1e3):
    if not hasattr(m, "v2_slack"):
        return 0
    penalty = 0
    for _id, ph in m.bus_phase_set:
        for t in m.time_set:
            penalty += m.v2_slack[_id, ph, t]
    return weight * penalty


def thermal_slack_penalty(m, weight=1e3):
    if not hasattr(m, "thermal_slack"):
        return 0

    penalty = 0
    for fb, tb, ph in m.branch_phase_set:
        for t in m.time_set:
            penalty += m.thermal_slack[fb, tb, ph, t]
    return weight * penalty


def swing_voltage_slack_penalty(m, weight=1e3):
    if not hasattr(m, "swing_v2_slack"):
        return 0
    penalty = 0
    for _id, ph in m.swing_phase_set:
        for t in m.time_set:
            penalty += m.swing_v2_slack[_id, ph, t]
    return weight * penalty


loss_objective = pyo.Objective(rule=loss_objective_rule, sense=pyo.minimize)

substation_power_objective = pyo.Objective(
    rule=substation_power_objective_rule, sense=pyo.minimize
)

voltage_deviation_objective = pyo.Objective(
    rule=voltage_deviation_objective_rule, sense=pyo.minimize
)

generation_curtailment_objective = pyo.Objective(
    rule=generation_curtailment_objective_rule, sense=pyo.minimize
)

generation_cost_with_substation_quadratic_penalty_objective = pyo.Objective(
    rule=generation_cost_with_substation_quadratic_penalty_objective_rule,
    sense=pyo.minimize,
)
