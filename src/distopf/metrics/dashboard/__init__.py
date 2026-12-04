"""Interactive EENS dashboard (needs the distopf[dashboard] extra).

>>> from distopf.metrics.dashboard import run_eens_dashboard
>>> run_eens_dashboard("ieee123_eens")
"""

try:
    import dash  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "The EENS dashboard needs Dash. Install it with "
        "`pip install distopf[dashboard]` (or `uv sync --extra dashboard`)."
    ) from exc

from distopf.metrics.dashboard.app import create_app, run_eens_dashboard

__all__ = ["create_app", "run_eens_dashboard"]
