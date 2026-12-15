"""Branch-attached regulators with fixed ratios or discrete tap selection."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pyomo.environ as pyo  # type: ignore

from distopf.pyomo_models.common.protocol import LindistModelProtocol
from distopf.pyomo_models.common.data import parse_phases
from distopf.pyomo_models.common.device_data import (
    cell_blank,
    cell_num,
    cell_opt_float,
    cell_required_float,
    case_num_taps,
    check_phases,
    finish_validation,
    reg_num_taps,
    reg_tap_step,
)


def validate_reg_data(data: pd.DataFrame, model: Any) -> None:
    """Validate branch membership, unique regulated phases, ratios, and taps."""
    errors: list[str] = []
    seen: set[tuple[int, int, str]] = set()
    for index, row in data.iterrows():
        label = f"regulator row {index}"
        from_bus = cell_required_float(row, "fb", label, errors)
        to_bus = cell_required_float(row, "tb", label, errors)
        if from_bus is None or to_bus is None:
            continue
        if from_bus != round(from_bus) or to_bus != round(to_bus):
            errors.append(f"{label}: fb and tb must be integer bus IDs")
            continue
        fb, tb = int(from_bus), int(to_bus)
        phases = check_phases(
            label, row.get("phases"), ("a", "b", "c", "s1", "s2"), errors
        )
        if phases is None:
            continue
        for phase in phases:
            key = (fb, tb, phase)
            if key not in model.branch_phase_set:
                errors.append(f"{label}: regulated branch phase {key} does not exist")
            if key in seen:
                errors.append(f"{label}: duplicate regulated branch phase {key}")
            seen.add(key)
            ratio_key = f"ratio_{phase}"
            tap = cell_opt_float(row, f"tap_{phase}", label, errors)
            if not cell_blank(row, ratio_key) and tap is None:
                errors.append(
                    f"{label}: tap_{phase} is required; {ratio_key} is derived from tap_{phase}"
                )
            if tap is not None and (
                tap != round(tap) or abs(tap) > reg_num_taps(row) / 2
            ):
                half = reg_num_taps(row) // 2
                errors.append(
                    f"{label}: tap_{phase} must be an integer in [{-half}, {half}]"
                )
    finish_validation("reg_data", errors, [], [])


def reg_tap_available(model: Any, fb: int, tb: int, phase: str, tap: int) -> bool:
    """Whether this regulator phase has tap position ``tap`` of the shared tap set."""
    return abs(tap - model.reg_neutral_tap) <= model.reg_half_taps[fb, tb, phase]


def _tap_limit(config: Any, name: str) -> int | None:
    """Read a tap-change limit option; None if unset, ValueError if not a count."""
    limit = getattr(config, name, None) if config else None
    if limit is None:
        return None
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return limit


def create_regulator_parameters(model: Any, case: Any) -> None:
    """Create regulator ratio parameter components from case data."""
    ratio = {
        (int(row.fb), int(row.tb), phase): 1.0
        + reg_tap_step(row) * cell_num(row, f"tap_{phase}", 0)
        for _, row in case.reg_data.iterrows()
        for phase in parse_phases(str(row.phases))
    }
    # Per-step state (fixed taps): mutable so a model can be reused across steps.
    model.reg_ratio = pyo.Param(
        model.reg_phase_set, initialize=ratio, default=1.0, mutable=True
    )


class RegulatorProvider:
    """Own regulator ratio, tap-selection, and tap-change constraints."""

    name = "regulators"

    def create_components(self, model: Any, case: Any, config: Any) -> None:
        """Create regulator parameters and optional tap-control components."""
        data = getattr(case, "reg_data", None)
        if data is None:
            data = pd.DataFrame()
        validate_reg_data(data, model)
        model.reg_phase_set = pyo.Set(
            initialize=[
                (int(row.fb), int(row.tb), phase)
                for _, row in data.iterrows()
                for phase in parse_phases(str(row.phases).strip())
            ],
            dimen=3,
        )
        if data.empty:
            model.reg_ratio = pyo.Param(model.reg_phase_set, default=1.0, mutable=True)
        else:
            create_regulator_parameters(model, case)

        model.v2_reg = pyo.Var(
            model.reg_phase_set,
            model.time_set,
            domain=pyo.NonNegativeReals,
            initialize=1,
        )
        if getattr(model, "reg_mi_enabled", False):
            # The tap index set is sized to the regulator with the most taps and
            # all share the neutral position. A regulator with fewer taps only has
            # the central positions; the rest are fixed to 0 and left out of the
            # constraints (see reg_tap_available).
            n_taps = case_num_taps(data)
            neutral = n_taps // 2
            model.reg_neutral_tap = neutral
            model.reg_half_taps = {
                (int(row.fb), int(row.tb), phase): reg_num_taps(row) // 2
                for _, row in data.iterrows()
                for phase in parse_phases(str(row.phases).strip())
            }
            # Tap position each regulator is at before the first time step.
            model.reg_start_tap = {
                (int(row.fb), int(row.tb), phase): int(cell_num(row, f"tap_{phase}", 0))
                for _, row in data.iterrows()
                for phase in parse_phases(str(row.phases).strip())
            }
            model.tap_set = pyo.RangeSet(0, n_taps)
            ratios = {
                (int(row.fb), int(row.tb), phase, k): 1.0
                + reg_tap_step(row) * (k - neutral)
                for _, row in data.iterrows()
                for phase in parse_phases(str(row.phases).strip())
                for k in range(n_taps + 1)
            }
            model.tap_ratio = pyo.Param(
                model.reg_phase_set, model.tap_set, initialize=ratios
            )
            model.tap_ratio_squared = pyo.Param(
                model.reg_phase_set,
                model.tap_set,
                initialize={key: value**2 for key, value in ratios.items()},
            )
            # Must exceed |v2_reg - tap_ratio_k^2 * v2| for every unselected tap,
            # i.e. (r_max^2 - r_min^2) * v_max^2: 0.4 * 1.05^2 = 0.44 for the usual
            # 0.9-1.1 ratio range. 10 is valid for any realistic case; a much larger
            # M (1e3 before) only makes the problem worse-scaled.
            model.reg_big_m = pyo.Param(initialize=10.0)
            model.u_reg = pyo.Var(
                model.reg_phase_set,
                model.tap_set,
                model.time_set,
                domain=pyo.Binary,
                initialize=lambda _m, _fb, _tb, _ph, tap, _t: (
                    1 if tap == neutral else 0
                ),
            )
            for (fb, tb, phase, tap, _t), u in model.u_reg.items():
                if not reg_tap_available(model, fb, tb, phase, tap):
                    u.fix(0)

    def active_power_injection(
        self, model: Any, bus: int, phase: str, time: Any
    ) -> Any:
        return 0

    def reactive_power_injection(
        self, model: Any, bus: int, phase: str, time: Any
    ) -> Any:
        return 0

    def add_constraints(self, model: Any, config: Any) -> None:
        if len(model.reg_phase_set) == 0:
            return
        control = getattr(model, "reg_mi_enabled", False)
        if control:
            self.add_tap_voltage_constraints(model)
            add_regulator_tap_sos1_constraints(model)
            tap_limit = _tap_limit(config, "reg_tap_change_limit")
            if tap_limit is not None:
                add_regulator_tap_change_limit_constraints(
                    model, max_tap_change=tap_limit
                )
            start_limit = _tap_limit(config, "reg_start_tap_limit")
            if start_limit is not None:
                add_regulator_start_tap_limit_constraints(
                    model, max_tap_change=start_limit
                )
        else:
            add_regulator_constraints(model)

    def add_tap_voltage_constraints(self, model: Any) -> None:
        """Link ``v2_reg`` to the selected tap; subclasses may use another formulation."""
        add_regulator_tap_big_m_constraints(model)


# ============ Regulator Constraints (Standard and MI) =================================
# ======================================================================================


def add_regulator_constraints(m: LindistModelProtocol) -> None:
    """
    v_reg = vi*reg_ratio^2
    """

    def regulator_rule(m: LindistModelProtocol, fb, tb, ph, t):
        return m.v2_reg[fb, tb, ph, t] == m.v2[fb, ph, t] * m.reg_ratio[fb, tb, ph] ** 2

    m.regulator_ratio = pyo.Constraint(m.reg_phase_set, m.time_set, rule=regulator_rule)


def add_regulator_tap_big_m_constraints(m: LindistModelProtocol) -> None:
    """Big-M link: v2_reg = tap_ratio_squared[k] * v2 when tap k is selected.

    Then: v_j = v2_reg - 2*r*p_ij - 2*x*q_ij
    """

    def reg_tap_upper(m: LindistModelProtocol, fb, tb, ph, k, t):
        if not reg_tap_available(m, fb, tb, ph, k):
            return pyo.Constraint.Skip
        return m.v2_reg[fb, tb, ph, t] - m.tap_ratio_squared[fb, tb, ph, k] * m.v2[
            fb, ph, t
        ] <= m.reg_big_m * (1 - m.u_reg[fb, tb, ph, k, t])

    def reg_tap_lower(m: LindistModelProtocol, fb, tb, ph, k, t):
        if not reg_tap_available(m, fb, tb, ph, k):
            return pyo.Constraint.Skip
        return m.v2_reg[fb, tb, ph, t] - m.tap_ratio_squared[fb, tb, ph, k] * m.v2[
            fb, ph, t
        ] >= -m.reg_big_m * (1 - m.u_reg[fb, tb, ph, k, t])

    m.reg_tap_upper = pyo.Constraint(
        m.reg_phase_set, m.tap_set, m.time_set, rule=reg_tap_upper
    )
    m.reg_tap_lower = pyo.Constraint(
        m.reg_phase_set, m.tap_set, m.time_set, rule=reg_tap_lower
    )


def add_regulator_tap_sos1_constraints(m: LindistModelProtocol) -> None:
    """Exactly one tap position is selected per regulator phase and time step.

    sum_k(u_reg[id, ph, k, t]) == 1 for all (id, ph, t)
    (named "SOS1"; it is a plain linear equality on the binaries)
    """

    def sos1_rule(m: LindistModelProtocol, fb, tb, ph, t):
        return (
            sum(
                m.u_reg[fb, tb, ph, k, t]
                for k in m.tap_set
                if reg_tap_available(m, fb, tb, ph, k)
            )
            == 1
        )

    m.reg_tap_sos1 = pyo.Constraint(m.reg_phase_set, m.time_set, rule=sos1_rule)


# ============ Regulator tap change limit ==============================================
# ======================================================================================


def add_regulator_tap_change_limit_constraints(
    m: LindistModelProtocol, max_tap_change: int = 2
) -> None:
    """
    Limit regulator tap changes between time steps.

    Parameters
    ----------
    m : LindistModelProtocol
        Pyomo model
    max_tap_change : int
        Maximum tap position change allowed per time step (default: 2)
    """
    if not getattr(m, "reg_mi_enabled", False):
        return

    def tap_change_limit_upper(m: LindistModelProtocol, fb, tb, ph, t):
        if t == pyo.value(m.start_step):
            return pyo.Constraint.Skip
        tap_t = sum(k * m.u_reg[fb, tb, ph, k, t] for k in m.tap_set)
        tap_prev = sum(k * m.u_reg[fb, tb, ph, k, t - 1] for k in m.tap_set)
        return tap_t - tap_prev <= max_tap_change

    def tap_change_limit_lower(m: LindistModelProtocol, fb, tb, ph, t):
        if t == pyo.value(m.start_step):
            return pyo.Constraint.Skip
        tap_t = sum(k * m.u_reg[fb, tb, ph, k, t] for k in m.tap_set)
        tap_prev = sum(k * m.u_reg[fb, tb, ph, k, t - 1] for k in m.tap_set)
        return tap_t - tap_prev >= -max_tap_change

    m.reg_tap_change_upper = pyo.Constraint(
        m.reg_phase_set, m.time_set, rule=tap_change_limit_upper
    )
    m.reg_tap_change_lower = pyo.Constraint(
        m.reg_phase_set, m.time_set, rule=tap_change_limit_lower
    )


def add_regulator_start_tap_limit_constraints(
    m: LindistModelProtocol, max_tap_change: int
) -> None:
    """Keep each regulator within ``max_tap_change`` taps of its ``reg_data`` tap.

    The window applies at the first time step, so a single-step model gets a tap
    window around the current taps. Later steps are limited by
    ``reg_tap_change_limit``, which this does not replace.
    """
    start = pyo.value(m.start_step)

    def tap_change(m: LindistModelProtocol, fb, tb, ph):
        tap = sum(k * m.u_reg[fb, tb, ph, k, start] for k in m.tap_set)
        return tap - (m.reg_neutral_tap + m.reg_start_tap[fb, tb, ph])

    m.reg_start_tap_upper = pyo.Constraint(
        m.reg_phase_set,
        rule=lambda m, fb, tb, ph: tap_change(m, fb, tb, ph) <= max_tap_change,
    )
    m.reg_start_tap_lower = pyo.Constraint(
        m.reg_phase_set,
        rule=lambda m, fb, tb, ph: tap_change(m, fb, tb, ph) >= -max_tap_change,
    )


__all__ = ["RegulatorProvider", "create_regulator_parameters", "validate_reg_data"]
