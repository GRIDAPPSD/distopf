"""Text log behind the dashboard's "Solver log" tab.

It collects run messages, the solver's own output (``PowerFlowResult.log``),
``distopf`` log records emitted during a run, and the tracebacks of failures,
so none of them have to be squeezed into the sidebar.
"""

from __future__ import annotations

import logging
import traceback
from contextlib import contextmanager
from datetime import datetime
from typing import Generator

from distopf.results import PowerFlowResult

MAX_LINES = 5000  # keep the page light after many runs


class SolverLog:
    """Append-only list of log lines, newest last."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def add(self, text: str) -> None:
        """Append ``text`` (may span several lines) with a time stamp."""
        stamp = datetime.now().strftime("%H:%M:%S")
        first, *rest = text.splitlines() or [""]
        self.lines.append(f"[{stamp}] {first}")
        self.lines.extend(f"           {line}" for line in rest)
        del self.lines[:-MAX_LINES]

    def add_result(self, result: PowerFlowResult) -> None:
        """Append the solver output kept on a result, if any."""
        if result.log:
            self.add(f"Solver output ({result.solver}):\n{result.log.rstrip()}")

    def add_error(self, title: str, error: Exception) -> None:
        """Append ``title`` followed by the exception's traceback."""
        details = "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )
        self.add(f"{title}\n{details.rstrip()}")

    def text(self) -> str:
        return "\n".join(self.lines)

    @contextmanager
    def capture_distopf_logging(self) -> Generator[None]:
        """Route ``distopf`` log records (INFO and up) into this log."""
        handler = _LogHandler(self)
        package_logger = logging.getLogger("distopf")
        old_level = package_logger.level
        package_logger.addHandler(handler)
        package_logger.setLevel(min(old_level or logging.INFO, logging.INFO))
        try:
            yield
        finally:
            package_logger.removeHandler(handler)
            package_logger.setLevel(old_level)


class _LogHandler(logging.Handler):
    def __init__(self, solver_log: SolverLog) -> None:
        super().__init__(logging.INFO)
        self.solver_log = solver_log

    def emit(self, record: logging.LogRecord) -> None:
        self.solver_log.add(f"{record.levelname} {record.name}: {record.getMessage()}")
