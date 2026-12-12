"""min, max and sqrt that accept plain numbers or Pyomo expressions of mutable Params.

Device bounds such as ``min(p_available, s_max)`` must stay live when a mutable
Param (for example ``gen_p_available``) is reassigned on a built model, so they
cannot be computed with ``pyo.value`` at build time. With plain numbers these
functions return plain numbers, so the same limit math is also used for validation.
"""

from __future__ import annotations

from typing import Any

import pyomo.environ as pyo  # type: ignore
from pyomo.common.numeric_types import native_numeric_types  # type: ignore


def _both_numbers(a: Any, b: Any) -> bool:
    return type(a) in native_numeric_types and type(b) in native_numeric_types


def expr_min(a: Any, b: Any) -> Any:
    if _both_numbers(a, b):
        return min(a, b)
    return pyo.Expr_if(IF=a <= b, THEN=a, ELSE=b)


def expr_max(a: Any, b: Any) -> Any:
    if _both_numbers(a, b):
        return max(a, b)
    return pyo.Expr_if(IF=a >= b, THEN=a, ELSE=b)


def q_range_with_fixed_p(s_max: Any, p: Any, lo: Any, hi: Any) -> tuple[Any, Any]:
    """Reactive range [lo, hi] narrowed to the rating left by a fixed P."""
    cap = pyo.sqrt(expr_max(0.0, s_max**2 - p**2))
    return expr_max(-cap, lo), expr_min(cap, hi)
