"""EXPERIMENTAL: regulator tap selection with a disaggregated (convex-hull) formulation.

Not wired into ``create_lindist_model`` or ``run_opf``. To try it, put
``McCormickRegulatorProvider()`` in place of ``RegulatorProvider()`` in the device list
passed to ``create_model`` (see ``tests/pyomo_models/test_mccormick_regulator.py``).
It has no CVXPY counterpart.

The existing ``RegulatorProvider`` links ``v2_reg = tap_ratio_squared[k] * v2`` for
the selected tap with a big-M pair. Its LP relaxation is weak: with fractional
``u`` the big-M terms are nearly slack.

This provider keeps the same binaries ``u_reg[fb, tb, ph, k, t]`` and adds a
continuous ``w_reg[fb, tb, ph, k, t]`` that stands for ``u[k] * v2[fb, ph, t]``::

    sum_k u[k]                      == 1
    sum_k w[k]                      == v2[fb, ph, t]
    v2_reg[fb, tb, ph, t]           == sum_k tap_ratio_squared[k] * w[k]
    L * u[k] <= w[k] <= U * u[k]

For the product ``w = u * v2`` with ``u`` in [0, 1] and ``v2`` in [L, U] the four
McCormick inequalities are ``w >= L*u``, ``w <= U*u``, ``w >= v2 - U*(1 - u)`` and
``w <= v2 - L*(1 - u)``. Summed over k with ``sum u = 1`` and ``sum w = v2`` the last
two follow from the first two (``w[k] >= v2 - sum_{j!=k} w[j] >= v2 - U*(1 - u[k])``),
so only the bounds above are needed. For binary ``u`` they force ``w[k] = 0`` when
``u[k] = 0`` and ``w[k] = v2`` when ``u[k] = 1``, so the model is exactly equivalent
to the big-M one, without any big-M constant.

Bounds L and U on ``v2[fb, ph, t]`` (``reg_w_bounds``):

* Hard voltage limits (the default): ``L = v_min**2`` and ``U = v_max**2`` of the
  regulator's from bus and phase, exactly the ``voltage_limits`` constraint, so no
  feasible point is cut off and the relaxation is as tight as the model allows.
* ``voltage_slacks=True`` or ``equality_only=True``: ``v2`` has no upper limit in the
  model (the slack is unbounded, or there are no limits at all). ``L = 0`` (``v2`` is
  nonnegative) and ``U = V2_UPPER_UNLIMITED`` (1.5 pu voltage). This does cut off
  ``v2 > 2.25``, i.e. voltages above 1.5 pu, which are not physical; they would be
  infeasible in practice anyway and a larger U only weakens the relaxation.
"""

from __future__ import annotations

from typing import Any

import pyomo.environ as pyo  # type: ignore

from distopf.pyomo_models.devices.regulator import (
    RegulatorProvider,
    reg_tap_available,
)

# Upper bound on v2 (1.5 pu voltage squared) when the model has no hard voltage limits.
V2_UPPER_UNLIMITED = 1.5**2


def reg_w_bounds(model: Any, fb: int, ph: str) -> tuple[float, float]:
    """Valid lower and upper bounds on ``v2[fb, ph, t]``; see the module docstring."""
    if getattr(model, "voltage_slacks", False) or getattr(model, "equality_only", False):
        return 0.0, V2_UPPER_UNLIMITED
    return pyo.value(model.v_min[fb, ph]) ** 2, pyo.value(model.v_max[fb, ph]) ** 2


class McCormickRegulatorProvider(RegulatorProvider):
    """``RegulatorProvider`` with the disaggregated tap-selection constraints."""

    def create_components(self, model: Any, case: Any, config: Any) -> None:
        super().create_components(model, case, config)
        if not getattr(model, "reg_mi_enabled", False):
            return
        model.w_reg = pyo.Var(
            model.reg_phase_set,
            model.tap_set,
            model.time_set,
            domain=pyo.NonNegativeReals,
            initialize=0,
        )
        for (fb, tb, phase, tap, _t), w in model.w_reg.items():
            if not reg_tap_available(model, fb, tb, phase, tap):
                w.fix(0)

    def add_constraints(self, model: Any, config: Any) -> None:
        super().add_constraints(model, config)
        if len(model.reg_phase_set) == 0 or not getattr(model, "reg_mi_enabled", False):
            return
        # The parent added SOS1, the tap-change limit (if any) and the big-M pair.
        # Keep the first two, swap the big-M pair for the disaggregated constraints.
        model.del_component(model.reg_tap_upper)
        model.del_component(model.reg_tap_lower)
        add_regulator_tap_mccormick_constraints(model)


def add_regulator_tap_mccormick_constraints(m: Any) -> None:
    """Add the ``w_reg`` constraints described in the module docstring."""

    def w_sum_rule(m, fb, tb, ph, t):
        return (
            sum(
                m.w_reg[fb, tb, ph, k, t]
                for k in m.tap_set
                if reg_tap_available(m, fb, tb, ph, k)
            )
            == m.v2[fb, ph, t]
        )

    def v2_reg_rule(m, fb, tb, ph, t):
        return m.v2_reg[fb, tb, ph, t] == sum(
            m.tap_ratio_squared[fb, tb, ph, k] * m.w_reg[fb, tb, ph, k, t]
            for k in m.tap_set
            if reg_tap_available(m, fb, tb, ph, k)
        )

    def w_lower_rule(m, fb, tb, ph, k, t):
        if not reg_tap_available(m, fb, tb, ph, k):
            return pyo.Constraint.Skip
        lower, _upper = reg_w_bounds(m, fb, ph)
        return m.w_reg[fb, tb, ph, k, t] >= lower * m.u_reg[fb, tb, ph, k, t]

    def w_upper_rule(m, fb, tb, ph, k, t):
        if not reg_tap_available(m, fb, tb, ph, k):
            return pyo.Constraint.Skip
        _lower, upper = reg_w_bounds(m, fb, ph)
        return m.w_reg[fb, tb, ph, k, t] <= upper * m.u_reg[fb, tb, ph, k, t]

    m.reg_w_sum = pyo.Constraint(m.reg_phase_set, m.time_set, rule=w_sum_rule)
    m.reg_w_v2_reg = pyo.Constraint(m.reg_phase_set, m.time_set, rule=v2_reg_rule)
    m.reg_w_lower = pyo.Constraint(
        m.reg_phase_set, m.tap_set, m.time_set, rule=w_lower_rule
    )
    m.reg_w_upper = pyo.Constraint(
        m.reg_phase_set, m.tap_set, m.time_set, rule=w_upper_rule
    )


__all__ = ["McCormickRegulatorProvider", "add_regulator_tap_mccormick_constraints"]
