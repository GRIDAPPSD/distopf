"""Interactive Dash dashboard for DistOPF cases and results.

Requires the optional extra: ``pip install distopf[dashboard]``.

>>> from distopf.dashboard import run_dashboard
>>> run_dashboard(result=result)   # or: result.dashboard()
"""

try:
    import dash  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "The DistOPF dashboard needs Dash. Install it with "
        "`pip install distopf[dashboard]` (or `uv sync --extra dashboard`)."
    ) from exc

from distopf.dashboard.app import DashboardState, create_app, run_dashboard

__all__ = ["DashboardState", "create_app", "run_dashboard"]
