"""Branch-attached regulators with fixed ratios or discrete tap selection (vectorized CVXPY).

``reg_ratio`` is an array ``(n_reg_phase,)`` aligned with ``reg_phase_set``;
``v2_reg`` is ``(n_reg_phase, n_steps)``. With discrete control, ``u_reg`` has
shape ``(n_reg_phase, n_tap, n_steps)`` and ``tap_ratio``/``tap_ratio_squared``
are arrays ``(n_reg_phase, n_tap)``.
"""

from __future__ import annotations

from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd

from distopf.cvxpy_models.devices.regulator import validate_reg_data
from distopf.cvxpy_models_performance.common.model import (
    CvxModel,
    IndexSet,
    add_constraint,
    column,
)
from distopf.pyomo_models.common.data import parse_phases
from distopf.pyomo_models.common.device_data import (
    case_num_taps,
    cell_num,
    reg_num_taps,
    reg_tap_step,
)
from distopf.pyomo_models.devices.regulator import _tap_limit, reg_tap_available


def create_regulator_parameters(model: Any, case: Any) -> None:
    """Create ``reg_ratio`` aligned with ``reg_phase_set``."""
    ratio = {
        (int(row.fb), int(row.tb), phase): 1.0
        + reg_tap_step(row) * cell_num(row, f"tap_{phase}", 0)
        for _, row in case.reg_data.iterrows()
        for phase in parse_phases(str(row.phases))
    }
    model.reg_ratio = np.array(
        [ratio.get(key, 1.0) for key in model.reg_phase_set], dtype=float
    )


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
        )
        if data.empty:
            model.reg_ratio = np.array([], dtype=float)
        else:
            create_regulator_parameters(model, case)

        model.add_var("v2_reg", model.reg_phase_set, nonneg=True, value=1.0)
        if getattr(model, "reg_mi_enabled", False):
            n_taps = case_num_taps(data)
            neutral = n_taps // 2
            steps = {
                (int(row.fb), int(row.tb), phase): reg_tap_step(row)
                for _, row in data.iterrows()
                for phase in parse_phases(str(row.phases).strip())
            }
            row_steps = np.array([steps[key] for key in model.reg_phase_set])
            model.tap_set = IndexSet(range(0, n_taps + 1))
            offsets = np.arange(n_taps + 1) - neutral
            model.tap_ratio = 1.0 + np.outer(row_steps, offsets)
            model.tap_ratio_squared = model.tap_ratio**2
            # Must exceed |v2_reg - tap_ratio_k^2 * v2| for every unselected tap,
            # i.e. (r_max^2 - r_min^2) * v_max^2: 0.4 * 1.05^2 = 0.44 for the usual
            # 0.9-1.1 ratio range. 10 is valid for any realistic case; a much larger
            # M (1e6 before) only makes the problem worse-scaled.
            model.reg_big_m = 10.0
            # The tap set is sized to the regulator with the most taps and all share
            # the neutral position; a regulator with fewer taps only has the central
            # positions (see reg_tap_available). The others are fixed to 0.
            model.reg_neutral_tap = neutral
            model.reg_half_taps = {
                (int(row.fb), int(row.tb), phase): reg_num_taps(row) // 2
                for _, row in data.iterrows()
                for phase in parse_phases(str(row.phases).strip())
            }
            # Tap position each regulator is at before the first time step.
            model.reg_start_tap = np.array(
                [
                    int(cell_num(row, f"tap_{phase}", 0))
                    for _, row in data.iterrows()
                    for phase in parse_phases(str(row.phases).strip())
                ]
            )
            model.reg_tap_mask = np.array(
                [
                    [reg_tap_available(model, fb, tb, ph, k) for k in model.tap_set]
                    for fb, tb, ph in model.reg_phase_set
                ],
                dtype=bool,
            )
            n_steps = len(model.time_set)
            upper = np.broadcast_to(
                model.reg_tap_mask[:, :, None], (*model.reg_tap_mask.shape, n_steps)
            ).astype(float)
            model.add_var(
                "u_reg",
                model.reg_phase_set,
                model.tap_set,
                boolean=True,
                value=0.0,
                bounds=None
                if model.reg_tap_mask.all()
                else [np.zeros_like(upper), upper],
            )
            initial = np.zeros(model.u_reg.shape)
            initial[:, neutral, :] = 1.0
            model.u_reg.value = initial

    def active_power_injection(self, model: Any) -> Any:
        return 0

    def reactive_power_injection(self, model: Any) -> Any:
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


def _from_rows(m: CvxModel) -> np.ndarray:
    return np.array(
        [m.bus_phase_set.pos[(fb, ph)] for fb, _tb, ph in m.reg_phase_set], dtype=int
    )


def add_regulator_constraints(m: CvxModel) -> None:
    """``v_reg = v_i * reg_ratio^2``."""
    add_constraint(
        m,
        "regulator_ratio",
        m.v2_reg == cp.multiply(column(m.reg_ratio**2), m.v2[_from_rows(m), :]),
        list(m.reg_phase_set),
    )


def add_regulator_tap_sos1_constraints(m: CvxModel) -> None:
    """Exactly one tap per regulator, with Big-M links to ``v2_reg``.

    ``v2_reg = tap_ratio_squared[k] * v2[fb]`` when tap k is selected.
    """
    keys = list(m.reg_phase_set)
    n_tap = len(m.tap_set)
    v2_from = m.v2[_from_rows(m), :]
    upper = []
    lower = []
    for k in range(n_tap):
        # Only regulators that have tap position k (see reg_tap_available).
        rows = np.flatnonzero(m.reg_tap_mask[:, k])
        gap = m.v2_reg[rows, :] - cp.multiply(
            column(m.tap_ratio_squared[rows, k]), v2_from[rows, :]
        )
        slack = m.reg_big_m * (1 - m.u_reg[:, k, :][rows, :])
        upper.append(gap <= slack)
        lower.append(gap >= -slack)
    add_constraint(m, "reg_tap_upper", upper, keys)
    add_constraint(m, "reg_tap_lower", lower, keys)
    available = m.reg_tap_mask[:, :, None].astype(float)
    add_constraint(
        m, "reg_tap_sos1", cp.sum(cp.multiply(available, m.u_reg), axis=1) == 1, keys
    )


def add_regulator_tap_change_limit_constraints(
    m: CvxModel, max_tap_change: int = 2
) -> None:
    """Limit regulator tap changes between consecutive time steps."""
    if not getattr(m, "reg_mi_enabled", False):
        return
    keys = list(m.reg_phase_set)
    n_tap = len(m.tap_set)
    if len(m.time_set) < 2:
        add_constraint(m, "reg_tap_change_upper", [], [])
        add_constraint(m, "reg_tap_change_lower", [], [])
        return
    taps = cp.sum(cp.multiply(np.arange(n_tap).reshape(1, n_tap, 1), m.u_reg), axis=1)
    change = taps[:, 1:] - taps[:, :-1]
    add_constraint(m, "reg_tap_change_upper", change <= max_tap_change, keys)
    add_constraint(m, "reg_tap_change_lower", change >= -max_tap_change, keys)


def add_regulator_start_tap_limit_constraints(m: CvxModel, max_tap_change: int) -> None:
    """Keep each regulator within ``max_tap_change`` taps of its ``reg_data`` tap.

    The window applies at the first time step only; later steps are limited by
    ``reg_tap_change_limit``, which this does not replace.
    """
    n_tap = len(m.tap_set)
    first_step = m.u_reg[:, :, 0]
    taps = cp.sum(cp.multiply(np.arange(n_tap).reshape(1, n_tap), first_step), axis=1)
    change = taps - (m.reg_neutral_tap + m.reg_start_tap)
    keys = list(m.reg_phase_set)
    add_constraint(m, "reg_start_tap_upper", change <= max_tap_change, keys)
    add_constraint(m, "reg_start_tap_lower", change >= -max_tap_change, keys)


__all__ = ["RegulatorProvider", "create_regulator_parameters", "validate_reg_data"]
