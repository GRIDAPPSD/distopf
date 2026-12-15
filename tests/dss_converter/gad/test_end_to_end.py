"""End to end: OpenDSS model -> GAD case -> LinDist OPF, and back to OpenDSS names.

``GadDSSToCSVConverter(dss).to_gad_case()`` feeds ``create_lindist_model``
directly; every device in the result must still name an OpenDSS element of
the circuit it came from (``conv.dss``, not the global OpenDSS instance).

The voltage limits are relaxed to 0.9-1.1 pu: with the regulator taps fixed
at their OpenDSS positions, ieee13 reaches 1.056 pu (FBS) and LinDist puts
ieee123 at 1.052 pu, so the converter's 0.95-1.05 pu limits are infeasible.
"""

from __future__ import annotations

import pyomo.environ as pyo
import pytest

from distopf import CASES_DIR, gad_models
from distopf.dss_importer.gad_dss_to_csv_converter import GadDSSToCSVConverter

DSS = CASES_DIR / "dss"
V_LIMITS = (0.9, 1.1)
needs_ipopt = pytest.mark.skipif(
    not pyo.SolverFactory("ipopt").available(exception_flag=False),
    reason="ipopt not available",
)


@pytest.fixture(autouse=True)
def _run_in_tmp_dir(tmp_path, monkeypatch):
    """OpenDSS monitors write CSV files into the working directory."""
    monkeypatch.chdir(tmp_path)


def solve_converted(dss_file, open_lines=()):
    """(converter, LinDist loss-minimising result) of an OpenDSS model."""
    conv = GadDSSToCSVConverter(dss_file, open_lines=open_lines)
    gad_case = conv.to_gad_case()
    gad_case.bus_data["v_min"], gad_case.bus_data["v_max"] = V_LIMITS
    model = gad_models.create_lindist_model(gad_case)
    gad_models.set_objective(model, gad_models.loss_objective_rule)
    return conv, gad_models.solve(model, "ipopt", duals=False)


def assert_solved_and_named_in_opendss(conv, result) -> None:
    assert str(result.results.solver.termination_condition) == "optimal"
    names = {name for frame in result.devices.values() for name in frame.device_name}
    assert names
    missing = sorted(
        name for name in names if conv.dss.Circuit.SetActiveElement(name) < 0
    )
    assert not missing


@needs_ipopt
def test_ieee13():
    conv, result = solve_converted(DSS / "ieee13_dss" / "IEEE13Nodeckt.dss")
    assert_solved_and_named_in_opendss(conv, result)


@needs_ipopt
def test_ieee123_with_the_tie_switches_open():
    conv, result = solve_converted(
        DSS / "ieee123_dss" / "IEEE123Master.dss", open_lines=("Line.sw7", "Line.sw8")
    )
    assert_solved_and_named_in_opendss(conv, result)


@needs_ipopt
@pytest.mark.slow
def test_ieee9500():
    conv, result = solve_converted(
        DSS / "ieee9500_dss" / "Master-unbal-initial-config.dss"
    )
    assert_solved_and_named_in_opendss(conv, result)
