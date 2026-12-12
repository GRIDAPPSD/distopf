"""Run a solve in a child process so the dashboard can cancel it.

A solver running inside the server process cannot be interrupted, so the job
runs in a spawned process that is killed (together with any solver program it
started, such as ``ipopt``) when the user cancels.
"""

from __future__ import annotations

import multiprocessing
import threading
import traceback
from multiprocessing.connection import Connection
from types import SimpleNamespace
from typing import Callable

import psutil

from distopf.dashboard.solver_log import SolverLog
from distopf.results import PowerFlowResult

POLL_SECONDS = 0.2
# The only parts of ``PowerFlowResult.raw_result`` the dashboard uses: setpoint
# frames that an exact power flow reads when it replays the OPF.
_KEPT_RAW_FIELDS = ("p_mpssd", "q_mpssd")


class RunCancelled(Exception):
    """The user cancelled the run."""


class RunFailed(Exception):
    """The job raised in the child process; the message is its traceback."""


def _picklable(result: PowerFlowResult) -> PowerFlowResult:
    """Drop ``model`` and shrink ``raw_result``: solver models cannot be pickled."""
    raw = result.raw_result
    result.model = None
    result.raw_result = SimpleNamespace(
        **{name: getattr(raw, name, None) for name in _KEPT_RAW_FIELDS}
    )
    return result


def _child(connection: Connection, job: Callable[[], PowerFlowResult]) -> None:
    """Child process: run ``job`` and send ``((kind, payload), log_lines)``."""
    log = SolverLog()
    try:
        with log.capture_distopf_logging():
            outcome = ("ok", _picklable(job()))
    except Exception:  # process boundary: re-raised in the parent as RunFailed
        outcome = ("error", traceback.format_exc())
    connection.send((outcome, log.lines))


def _kill_process_tree(process: multiprocessing.process.BaseProcess) -> None:
    """Kill ``process`` and everything it started."""
    if not process.is_alive():
        return
    try:
        parent = psutil.Process(process.pid)
        for child in parent.children(recursive=True):
            child.kill()
        parent.kill()
    except psutil.NoSuchProcess:  # exited on its own in the meantime
        pass


def run_in_subprocess(
    job: Callable[[], PowerFlowResult],
    cancelled: threading.Event,
    log: SolverLog,
) -> PowerFlowResult:
    """Run the picklable ``job`` in a child process and return its result.

    The child's log lines are appended to ``log``. Raises ``RunCancelled`` once
    ``cancelled`` is set (the child is killed) and ``RunFailed`` if the job
    raised or the child died.
    """
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(sender, job), daemon=True)
    process.start()
    sender.close()  # so the pipe reports EOF if the child dies without a reply
    try:
        while not receiver.poll(POLL_SECONDS):
            if cancelled.is_set():
                raise RunCancelled("Run cancelled.")
        try:
            (kind, payload), lines = receiver.recv()
        except EOFError:
            process.join()
            raise RunFailed(f"Solver process exited with code {process.exitcode}.")
    finally:
        _kill_process_tree(process)
        process.join()
    log.lines.extend(lines)
    if kind == "error":
        raise RunFailed(payload)
    return payload
