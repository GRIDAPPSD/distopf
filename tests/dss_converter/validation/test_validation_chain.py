"""L2 and L3 of the GAD validation chain (L1 is in ``test_conversion_error.py``).

L2, ``fbs_vs_opendss``: FBS on ``to_fbs_case(gad_case)`` vs OpenDSS on the GAD
writer's export of the same case. Both solve the same tables, so what is left
is the difference between the two power-flow models (bounds measured 2026-12-10):

* triplex_pv: ~1e-6.
* ieee123_30der: 1.5e-5 pu voltage, 1.3e-4 pu flow. FBS's linear CVR load
  model vs OpenDSS's exponential model=4; with CVR off it is 5e-6 / 1.7e-5.
* smartds_small (t=36): 1.1e-4 pu voltage, 3.4e-4 pu P. The transformer core
  shunts; without them it is 1e-6 / 3e-5.
* ieee9500: 1.7e-4 pu voltage (shunts), 1.5e-2 pu Q on the 69 kV lines: FBS
  reports branch flows without the from-end half of the line charging, OpenDSS
  includes it (1e-3 pu with charging off).

L3, ``opf_vs_fbs``: an OPF result vs FBS with the OPF's device setpoints.

* LinDist is linearised, so the error is the LinDist error (2e-3 pu voltage on
  ieee123); the GAD model must be no worse than pyomo_models' LinDist.
* BranchFlow needs the current angle differences ``d`` from a power flow
  (``set_current_angles``). Its voltage-drop equation subtracts the
  ``|Z|^2 l`` terms instead of adding them (pyomo_models has the same sign), so
  on a balanced line the voltages are 3.9e-3 pu off; with the sign flipped they
  are 3e-8. That check is a strict xfail until the sign is fixed in both
  packages. On ieee123 the error is 5e-4 pu (4e-4 with the sign flipped: the
  rest is the 120-degree voltage-angle approximation on an unbalanced feeder).
* The FBS replay of the OPF setpoints agrees with the OpenDSS replay through
  the GAD writer to the L2 level, and OpenDSS reads back the setpoints.
"""

from __future__ import annotations

import copy
from functools import cache

import pandas as pd
import pytest

from distopf import CASES_DIR, gad_models, pyomo_models
from distopf.dss_importer.dss_to_csv_converter import DSSToCSVConverter
from distopf.dss_importer.gad_csv_to_dss_converter import run_opendss_gad
from distopf.dss_importer.gad_dss_to_csv_converter import (
    GadDSSToCSVConverter,
    open_dss_lines,
)
from distopf.dss_importer.validation import (
    PowerFlowError,
    _case_from_converter,
    _compare_results,
    _convert_at_step,
    compare_power_flows,
    fbs_vs_opendss,
    opf_vs_fbs,
)
from distopf.fbs import run_fbs_with_opf_setpoints
from distopf.gad_models.common.case import GadCase
from distopf.gad_models.common.fbs_case import to_fbs_case
from distopf.gad_models.common.migrate import to_gad_case
from distopf.gad_models.network.bfm import set_current_angles
from tests.gad_models.test_parity_pyomo import (
    LOSS,
    NETWORK_VARIABLES,
    SCALED_LOSS,
    needs_ipopt,
    q_control_case,
    start_currents,
    start_network,
)

DSS = CASES_DIR / "dss"
MODELS = {
    "ieee123_30der": (
        DSS / "ieee123_30der" / "IEEE123Master.dss",
        0,
        ("Line.sw7", "Line.sw8"),
    ),
    "triplex_pv": (DSS / "triplex_pv" / "triplex_pv.dss", 0, ()),
    "smartds_small": (DSS / "smartds_small" / "opendss" / "Master.dss", 36, ()),
    "ieee9500": (DSS / "ieee9500_dss" / "Master-unbal-initial-config.dss", 0, ()),
}
SHUNTS = [f"{kind}_sh_{phase}" for kind in "gb" for phase in "abc"]


@pytest.fixture(autouse=True)
def _run_in_tmp_dir(tmp_path, monkeypatch):
    """OpenDSS monitors write CSV files into the working directory."""
    monkeypatch.chdir(tmp_path)


@cache
def _converted(name: str) -> GadCase:
    dss_file, t, open_lines = MODELS[name]
    conv = GadDSSToCSVConverter(dss_file, schedule_steps=t + 1, open_lines=open_lines)
    _convert_at_step(conv, t)
    return conv.to_gad_case()


def converted(name: str) -> tuple[GadCase, int]:
    """A fresh copy of the GAD conversion of ``name`` and its time step."""
    return copy.deepcopy(_converted(name)), MODELS[name][1]


def assert_within(error: PowerFlowError, max_dv: float, max_flow: float) -> None:
    assert error.n_voltages > 0 and error.n_flows > 0
    assert error.n_unmatched_flows == 0
    assert error.max_dv <= max_dv, (error.max_dv, error.worst_bus, error.worst_phase)
    assert error.max_dp <= max_flow, error.max_dp
    assert error.max_dq <= max_flow, error.max_dq


# --------------------------------------------------------------------- L2
@pytest.mark.parametrize(
    "name, max_dv, max_flow",
    [
        ("triplex_pv", 1e-5, 1e-5),
        ("ieee123_30der", 2e-5, 2e-4),
        ("smartds_small", 2e-4, 5e-4),
    ],
)
def test_fbs_matches_opendss_on_the_gad_export(name, max_dv, max_flow):
    gad_case, t = converted(name)
    assert_within(fbs_vs_opendss(gad_case, t), max_dv, max_flow)


def test_without_cvr_ieee123_matches_to_1e_5():
    gad_case, t = converted("ieee123_30der")
    gad_case.load_data[["cvr_p", "cvr_q"]] = 0.0
    assert_within(fbs_vs_opendss(gad_case, t), 1e-5, 5e-5)


def test_without_transformer_shunts_smartds_matches_to_1e_5():
    gad_case, t = converted("smartds_small")
    for column in SHUNTS:
        values = gad_case.branch_data[column]
        gad_case.branch_data[column] = values.where(values.isna(), 0.0)
    assert_within(fbs_vs_opendss(gad_case, t), 1e-5, 5e-5)


@pytest.mark.slow
def test_fbs_matches_opendss_on_the_gad_export_ieee9500():
    gad_case, t = converted("ieee9500")
    error = fbs_vs_opendss(gad_case, t)
    assert error.n_unmatched_flows == 0
    assert error.max_dv <= 2e-4
    assert error.max_dp <= 2e-4
    assert error.max_dq <= 2e-2  # line-charging reporting convention, see above


def test_gad_writer_is_as_close_to_fbs_as_the_old_writer():
    """On the same model the GAD export is within 1.2x of the old CSV->DSS writer."""
    dss_file, t, open_lines = MODELS["ieee123_30der"]
    old = DSSToCSVConverter(dss_file, schedule_steps=t + 1)
    open_dss_lines(old.dss, open_lines)
    _convert_at_step(old, t)
    case = _case_from_converter(old, t)
    old_error = _compare_results(case.run_fbs(), case.run_pf(solver="opendss"))
    gad_case, _ = converted("ieee123_30der")
    gad_error = fbs_vs_opendss(gad_case, t)
    for metric in ("max_dv", "max_dp", "max_dq"):
        assert getattr(gad_error, metric) <= 1.2 * getattr(old_error, metric), metric


# --------------------------------------------------------------------- L3
@cache
def _lindist_q_control():
    """(gad case, gad result, pyomo error vs FBS) for LinDist Q control on ieee123."""
    case = q_control_case()
    gad_case = to_gad_case(case)  # generators equal per phase -> ganged = balanced
    case.gen_data["balanced"] = True
    pyomo_model = pyomo_models.create_lindist_model(case)
    pyomo_models.set_objective(pyomo_model, SCALED_LOSS["lindist"])
    pyomo_model.gen_p_limits.deactivate()  # duplicate of gen_constant_p, see parity tests
    pyomo_result = pyomo_models.to_power_flow_result(
        pyomo_models.solve(pyomo_model, "ipopt", duals=False), case
    )
    replay = run_fbs_with_opf_setpoints(case, pyomo_result)

    def at_0(frame):
        return frame[frame["t"] == 0]

    pyomo_error = compare_power_flows(
        *(
            at_0(frame)
            for frame in (
                pyomo_result.voltages,
                pyomo_result.active_power_flows,
                pyomo_result.reactive_power_flows,
                replay.voltages,
                replay.active_power_flows,
                replay.reactive_power_flows,
            )
        )
    )
    gad_model = gad_models.create_lindist_model(gad_case)
    gad_models.set_objective(gad_model, SCALED_LOSS["lindist"])
    gad_result = gad_models.solve(gad_model, "ipopt", duals=False)
    return gad_case, gad_result, pyomo_error


@needs_ipopt
def test_lindist_is_no_worse_than_pyomo_lindist():
    gad_case, gad_result, pyomo_error = _lindist_q_control()
    gad_error = opf_vs_fbs(gad_case, gad_result)
    assert gad_error.n_unmatched_flows == 0
    for metric in ("max_dv", "mean_dv", "max_dp", "max_dq"):
        assert getattr(gad_error, metric) <= getattr(pyomo_error, metric) + 1e-6, metric
    # The LinDist error itself (measured 1.8e-3 pu, 3.4e-2 pu Q).
    assert gad_error.max_dv < 3e-3


def assert_opendss_replays_the_setpoints(gad_case: GadCase, result, t: int) -> None:
    """FBS and OpenDSS agree on the OPF setpoints, and OpenDSS reads them back."""
    setpoints = gad_models.result_setpoints(result, t)
    assert_within(fbs_vs_opendss(gad_case, t, setpoints), 1e-5, 5e-5)
    _, devices = run_opendss_gad(gad_case, setpoints=setpoints, t=t)
    for table in ("gen_data", "pv_data", "bat_data"):
        if table in setpoints:
            wanted = setpoints[table][["p", "q"]]
            got = devices[table].loc[wanted.index, ["p", "q"]]
            pd.testing.assert_frame_equal(got, wanted, atol=1e-6, check_dtype=False)
    if "cap_data" in setpoints:
        wanted = setpoints["cap_data"]["u"]
        assert (devices["cap_data"].loc[wanted.index, "u"] == wanted).all()
    if "reg_data" in setpoints:
        wanted = setpoints["reg_data"]["tap"]
        assert (devices["reg_data"].loc[wanted.index, "tap"] == wanted).all()


@needs_ipopt
def test_lindist_setpoints_replay_in_opendss():
    gad_case, gad_result, _ = _lindist_q_control()
    assert_opendss_replays_the_setpoints(gad_case, gad_result, gad_case.start_step)


def solve_branchflow(gad_case: GadCase):
    """BranchFlow from a LinDist start, ``d`` from FBS on the LinDist setpoints."""
    lindist = gad_models.create_lindist_model(gad_case)
    gad_models.set_objective(lindist, LOSS["lindist"])
    lindist_result = gad_models.solve(lindist, "ipopt", duals=False)
    t = gad_case.start_step
    setpoints = gad_models.result_setpoints(lindist_result, t)
    fbs = to_fbs_case(gad_case, t, setpoints).run_fbs()
    model = gad_models.create_nl_branchflow_model(gad_case)
    gad_models.set_objective(model, LOSS["branchflow"])
    start_network(model, lindist, NETWORK_VARIABLES)
    start_currents(model)
    set_current_angles(model, fbs.current_angles)
    return gad_models.solve(model, "ipopt", duals=False)


@cache
def _test_line() -> GadCase:
    conv = DSSToCSVConverter(DSS / "test_line" / "main.dss")
    case = _case_from_converter(conv, 0)
    case.bus_data["v_min"], case.bus_data["v_max"] = 0.5, 1.5
    return to_gad_case(case)


@needs_ipopt
def test_branchflow_flows_match_fbs_on_a_balanced_line():
    gad_case = _test_line()
    error = opf_vs_fbs(gad_case, solve_branchflow(gad_case))
    assert error.max_dp <= 2e-4  # 8e-5 measured; 5e-7 with the sign fixed
    assert error.max_dq <= 5e-4  # 2e-4 measured; 3e-7 with the sign fixed


@needs_ipopt
@pytest.mark.xfail(
    strict=True,
    reason="BranchFlow voltage drop subtracts the |Z|^2 l terms (pyomo_models too); "
    "3.9e-3 pu off, 3e-8 with the sign flipped",
)
def test_branchflow_voltages_match_fbs_on_a_balanced_line():
    gad_case = _test_line()
    error = opf_vs_fbs(gad_case, solve_branchflow(gad_case))
    assert error.max_dv <= 1e-5


@cache
def _branchflow_q_control():
    gad_case = to_gad_case(q_control_case())
    return gad_case, solve_branchflow(gad_case)


@needs_ipopt
def test_branchflow_matches_fbs_on_ieee123():
    gad_case, result = _branchflow_q_control()
    assert str(result.results.solver.termination_condition) == "optimal"
    # 5.0e-4 pu voltage, 1.8e-5 pu P, 2.5e-4 pu Q measured (see module docstring).
    assert_within(opf_vs_fbs(gad_case, result), 1e-3, 5e-4)


@needs_ipopt
def test_branchflow_setpoints_replay_in_opendss():
    gad_case, result = _branchflow_q_control()
    assert_opendss_replays_the_setpoints(gad_case, result, gad_case.start_step)
