"""Running a solve in a child process that can be cancelled."""

import multiprocessing
import os
import threading
import time
from functools import partial

import pytest

import distopf as opf
from distopf.dashboard.app import load_case, run_case
from distopf.dashboard.cancellable import RunCancelled, RunFailed, run_in_subprocess
from distopf.dashboard.solver_log import SolverLog


def _never_finishes():
    time.sleep(120)


def _raises():
    raise ValueError("boom")


def _dies():
    os._exit(3)


def test_child_process_returns_the_opf_result_without_the_solver_model():
    case = load_case(opf.CASES_DIR / "csv" / "ieee13")
    log = SolverLog()
    job = partial(run_case, case, "opf", "loss_min", "", "lindist", "pyomo")
    result = run_in_subprocess(job, threading.Event(), log)
    assert result.converged
    assert len(result.voltages) > 0
    assert result.model is None
    assert log.lines  # the child's log lines reach the parent's log


def test_cancel_stops_the_child_process():
    cancelled = threading.Event()
    threading.Timer(1.0, cancelled.set).start()
    started = time.time()
    with pytest.raises(RunCancelled):
        run_in_subprocess(_never_finishes, cancelled, SolverLog())
    assert time.time() - started < 60  # not the 120 s the job would take
    assert multiprocessing.active_children() == []


def test_job_error_is_raised_with_the_child_traceback():
    with pytest.raises(RunFailed, match="ValueError: boom"):
        run_in_subprocess(_raises, threading.Event(), SolverLog())


def test_child_dying_without_a_result_is_reported():
    with pytest.raises(RunFailed, match="exited with code 3"):
        run_in_subprocess(_dies, threading.Event(), SolverLog())
