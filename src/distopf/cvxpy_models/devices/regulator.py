"""Branch-attached regulators with fixed ratios or discrete tap selection (CVXPY).

Mirror of ``pyomo_models.devices.regulator``.
"""

from __future__ import annotations

from typing import Any

import cvxpy as cp
import pandas as pd

from distopf.cvxpy_models.common.model import (
    SKIP,
    CvxModel,
    IndexSet,
    ParamDict,
    VarDict,
    add_constraint,
    index_product,
)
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
from distopf.pyomo_models.devices.regulator import _tap_limit, reg_tap_available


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


def create_regulator_parameters(model: Any, case: Any) -> None:
    """Create regulator ratio parameters from case data."""
    ratio = {
        (int(row.fb), int(row.tb), phase): 1.0
        + reg_tap_step(row) * cell_num(row, f"tap_{phase}", 0)
        for _, row in case.reg_data.iterrows()
        for phase in parse_phases(str(row.phases))
    }
    model.reg_ratio = ParamDict(ratio, default=1.0)


class RegulatorProvider:
    """Own regulator ratio, tap-selection, and tap-change constraints."""

    name = "regulators"

    def create_components(self, model: Any, case: Any, config: Any) -> None:
        data = getattr(case, "reg_data", None)
        if data is None:
            data = pd.DataFrame()
        validate_reg_data(data, model)
        model.reg_phase_set = IndexSet(
            [
                (int(row.fb), int(row.tb), phase)
                for _, row in data.iterrows()
                for phase in parse_phases(str(row.phases).strip())
            ],
            dimen=3,
        )
        if data.empty:
            model.reg_ratio = ParamDict({}, default=1.0)
        else:
            create_regulator_parameters(model, case)

        model.v2_reg = VarDict(
            index_product(model.reg_phase_set, model.time_set),
            nonneg=True,
            initialize=1.0,
        )
        if getattr(model, "reg_mi_enabled", False):
            # Tap index set sized to the regulator with the most taps; all share
            # the neutral position. Fewer-tap regulators only have the central
            # positions (see reg_tap_available); the rest are fixed to 0 below.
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
            model.tap_set = IndexSet(range(0, n_taps + 1), dimen=1)
            ratios = {
                (int(row.fb), int(row.tb), phase, k): 1.0
                + reg_tap_step(row) * (k - neutral)
                for _, row in data.iterrows()
                for phase in parse_phases(str(row.phases).strip())
                for k in range(n_taps + 1)
            }
            model.tap_ratio = ParamDict(ratios)
            model.tap_ratio_squared = ParamDict(
                {key: value**2 for key, value in ratios.items()}
            )
            # Must exceed |v2_reg - tap_ratio_k^2 * v2| for every unselected tap,
            # i.e. (r_max^2 - r_min^2) * v_max^2: 0.4 * 1.05^2 = 0.44 for the usual
            # 0.9-1.1 ratio range. 10 is valid for any realistic case; a much larger
            # M (1e6 before) only makes the problem worse-scaled.
            model.reg_big_m = 10.0
            model.u_reg = VarDict(
                index_product(model.reg_phase_set, model.tap_set, model.time_set),
                boolean=True,
                initialize=lambda _fb, _tb, _ph, tap, _t: (
                    1.0 if tap == neutral else 0.0
                ),
            )
            # Pyomo fixes these to 0 (u.fix(0)). A bounds=[0, 0] binary keeps the
            # key set equal to Pyomo's and makes the tap-change sums see 0. The
            # value is set so results read 0 even when the variable is unused.
            for (fb, tb, phase, tap, time), _ in list(model.u_reg.items()):
                if not reg_tap_available(model, fb, tb, phase, tap):
                    fixed = cp.Variable(boolean=True, bounds=[0, 0])
                    fixed.value = 0.0
                    model.u_reg[fb, tb, phase, tap, time] = fixed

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


def add_regulator_constraints(m: CvxModel) -> None:
    """``v_reg = v_i * reg_ratio^2``."""

    def regulator_rule(m, fb, tb, ph, t):
        return m.v2_reg[fb, tb, ph, t] == m.v2[fb, ph, t] * m.reg_ratio[fb, tb, ph] ** 2

    add_constraint(m, "regulator_ratio", (m.reg_phase_set, m.time_set), regulator_rule)


def add_regulator_tap_sos1_constraints(m: CvxModel) -> None:
    """Exactly one tap per regulator, with Big-M links to ``v2_reg``.

    ``v2_reg = tap_ratio_squared[k] * v2[fb]`` when tap k is selected.
    """

    def sos1_rule(m, fb, tb, ph, t):
        return (
            sum(
                m.u_reg[fb, tb, ph, k, t]
                for k in m.tap_set
                if reg_tap_available(m, fb, tb, ph, k)
            )
            == 1
        )

    def reg_tap_upper(m, fb, tb, ph, k, t):
        if not reg_tap_available(m, fb, tb, ph, k):
            return SKIP
        return m.v2_reg[fb, tb, ph, t] - m.tap_ratio_squared[fb, tb, ph, k] * m.v2[
            fb, ph, t
        ] <= m.reg_big_m * (1 - m.u_reg[fb, tb, ph, k, t])

    def reg_tap_lower(m, fb, tb, ph, k, t):
        if not reg_tap_available(m, fb, tb, ph, k):
            return SKIP
        return m.v2_reg[fb, tb, ph, t] - m.tap_ratio_squared[fb, tb, ph, k] * m.v2[
            fb, ph, t
        ] >= -m.reg_big_m * (1 - m.u_reg[fb, tb, ph, k, t])

    add_constraint(
        m, "reg_tap_upper", (m.reg_phase_set, m.tap_set, m.time_set), reg_tap_upper
    )
    add_constraint(
        m, "reg_tap_lower", (m.reg_phase_set, m.tap_set, m.time_set), reg_tap_lower
    )
    add_constraint(m, "reg_tap_sos1", (m.reg_phase_set, m.time_set), sos1_rule)


def add_regulator_tap_change_limit_constraints(
    m: CvxModel, max_tap_change: int = 2
) -> None:
    """Limit regulator tap changes between consecutive time steps."""
    if not getattr(m, "reg_mi_enabled", False):
        return

    def _taps(m, fb, tb, ph, t):
        return sum(k * m.u_reg[fb, tb, ph, k, t] for k in m.tap_set)

    def tap_change_limit_upper(m, fb, tb, ph, t):
        if t == m.start_step:
            return SKIP
        return _taps(m, fb, tb, ph, t) - _taps(m, fb, tb, ph, t - 1) <= max_tap_change

    def tap_change_limit_lower(m, fb, tb, ph, t):
        if t == m.start_step:
            return SKIP
        return _taps(m, fb, tb, ph, t) - _taps(m, fb, tb, ph, t - 1) >= -max_tap_change

    add_constraint(
        m, "reg_tap_change_upper", (m.reg_phase_set, m.time_set), tap_change_limit_upper
    )
    add_constraint(
        m, "reg_tap_change_lower", (m.reg_phase_set, m.time_set), tap_change_limit_lower
    )


def add_regulator_start_tap_limit_constraints(m: CvxModel, max_tap_change: int) -> None:
    """Keep each regulator within ``max_tap_change`` taps of its ``reg_data`` tap.

    The window applies at the first time step, so a single-step model gets a tap
    window around the current taps. Later steps are limited by
    ``reg_tap_change_limit``, which this does not replace.
    """
    start = m.start_step

    def tap_change(m, fb, tb, ph):
        tap = sum(k * m.u_reg[fb, tb, ph, k, start] for k in m.tap_set)
        return tap - (m.reg_neutral_tap + m.reg_start_tap[fb, tb, ph])

    add_constraint(
        m,
        "reg_start_tap_upper",
        (m.reg_phase_set,),
        lambda m, fb, tb, ph: tap_change(m, fb, tb, ph) <= max_tap_change,
    )
    add_constraint(
        m,
        "reg_start_tap_lower",
        (m.reg_phase_set,),
        lambda m, fb, tb, ph: tap_change(m, fb, tb, ph) >= -max_tap_change,
    )


__all__ = ["RegulatorProvider", "create_regulator_parameters", "validate_reg_data"]
