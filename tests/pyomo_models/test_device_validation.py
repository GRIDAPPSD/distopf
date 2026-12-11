"""Each device of ``pyomo_models`` (LinDist) against two independent power flows.

One test per device type, on the balanced three-phase line of
``cases/dss/test_line`` with one device added. Each test solves the LinDist OPF,
replays the OPF setpoints (generator and battery power, capacitor states,
regulator taps) in

* FBS, the forward-backward sweep (``case.run_pf(opf_result=...)``), and
* OpenDSS (``case.run_pf(solver="opendss", opf_result=...)``),

and asserts that

a. the LinDist voltages are within a measured bound of the FBS replay (LinDist
   neglects losses, so the error grows with line loading; ~1e-3 pu at load 0.5),
b. FBS and OpenDSS agree with each other (validates the reference itself, so a
   device-specific FBS or OpenDSS writer bug cannot hide), and
c. the device's own relation holds exactly in the OPF result (setpoint, limit,
   injection, ratio, state of charge).

Measured 2026-12-10 (pu; load scale 0.5). V is the largest voltage difference,
S the largest P or Q branch-flow difference. Asserted bounds are 1.5-2x the
measured values (see the bounds in each test).

    test                        LinDist-FBS V   FBS-OpenDSS V   FBS-OpenDSS S
    load_cvr                    7.2e-04         1.6e-05         2.9e-04
    generator fixed             1.6e-04         6.0e-07         5.8e-06
    generator Q control         1.5e-04         5.6e-07         4.9e-06
    generator P (curtailment)   1.1e-03         3.8e-07         1.3e-06
    generator PQ control        4.9e-05         2.8e-07         1.5e-06
    capacitor fixed / on        6.8e-04         2.2e-06         3.9e-05
    capacitor switched off      7.9e-06         1.1e-07         1.4e-06
    battery (4 steps)           5.0e-04         2.6e-06         4.8e-05
    regulator fixed tap         1.9e-04         9.0e-06         1.2e-05
    regulator tap control       2.0e-04         4.9e-06         2.5e-06
    line charging               8.1e-04         5.3e-06         2.5e-02 (5.8e-05 corrected)
    transformer shunt           1.9e-03         3.0e-04         3.9e-03 (5.3e-05 corrected)

Known benign differences between FBS and OpenDSS (not bugs; the bounds and the
dedicated corrections below document them):

* CVR: the model and FBS use p = p0 (1 + cvr/2 (v^2 - 1)); OpenDSS Load
  model=4 is exponential, so voltages differ by ~2e-5 and flows by ~3e-4.
* Line charging: the model and FBS report branch flows without the from-end half
  of the charging, OpenDSS includes it (up to 2.5e-2 pu Q here). The line
  charging test corrects for exactly that half instead of loosening a bound.
* Transformer core shunt: OpenDSS includes it in the transformer terminal flow
  (g and b pu) and voltages differ by ~3e-4 pu. Same treatment.
* OpenDSS stops at its default convergence tolerance of 1e-4 pu, which limits
  FBS-OpenDSS agreement to ~1e-5 in voltage and ~1e-4 in flows.

Mixed-integer cases (switched capacitor, regulator tap control) use HiGHS and
the LP objective ``substation_power``. Existing coverage not repeated here:
``test_regulator_big_m.py`` (big-M against fixed taps), ``test_transformer_shunt.py``
(shunt raises substation flow).
"""

from __future__ import annotations

import contextlib
import importlib.util
import tempfile
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import pyomo.environ as pyo
import pytest

from distopf import CASES_DIR, Case
from distopf.dss_importer.dss_to_csv_converter import DSSToCSVConverter
from distopf.results import PowerFlowResult

pytestmark = [
    pytest.mark.skipif(
        not pyo.SolverFactory("ipopt").available(exception_flag=False),
        reason="ipopt not available",
    ),
    pytest.mark.skipif(
        importlib.util.find_spec("opendssdirect") is None,
        reason="opendssdirect not available",
    ),
]
needs_highs = pytest.mark.skipif(
    not pyo.SolverFactory("appsi_highs").available(exception_flag=False),
    reason="appsi_highs not available",
)
MI = dict(solver="appsi_highs", objective="substation_power")

PHASES = ["a", "b", "c"]
LOAD_BUS = 3
EXACT = 1e-6  # relations hold to solver tolerance (ipopt 1e-8)
BINDING = 1e-4  # an interior-point solution sits ~3e-6 inside an active limit


# ------------------------------------------------------------ case building


def build_case(
    dss_file: str = "test_line/main.dss",
    *,
    gen: Optional[dict] = None,
    cap: Optional[dict] = None,
    bat: Optional[dict] = None,
    v_limits: tuple[float, float] = (0.5, 1.5),
    load_scale: float = 0.5,
    reg_taps: Optional[int] = None,
    line_charging: Optional[float] = None,
    shunt: Optional[tuple[float, float]] = None,
    cvr: Optional[tuple[float, float]] = None,
    schedules: Optional[pd.DataFrame] = None,
    n_steps: int = 1,
) -> Case:
    """The balanced line (bus 1 swing, load at bus 3) with one device added.

    ``gen``, ``cap`` and ``bat`` are keyword dictionaries for the row builders
    below. ``reg_taps`` sets the tap of all three phases of the ``test_reg``
    regulator, ``line_charging`` sets b_{a,b,c} on every branch, ``shunt`` turns
    branch 2->3 into a transformer with core shunt (g_sh, b_sh) drawn at bus 2,
    and ``cvr`` sets (cvr_p, cvr_q) on every bus. Loads are scaled by
    ``load_scale``; at 1.0 LinDist is about 4e-3 pu off, at 0.5 about 1e-3 pu.
    """
    conv = DSSToCSVConverter(CASES_DIR / "dss" / dss_file)
    branch, bus, reg = conv.branch_data, conv.bus_data, conv.reg_data
    bus[["v_min", "v_max"]] = v_limits
    bus[["pl_a", "pl_b", "pl_c", "ql_a", "ql_b", "ql_c"]] *= load_scale
    if cvr is not None:
        bus[["cvr_p", "cvr_q"]] = cvr
    if line_charging is not None:
        branch[["b_a", "b_b", "b_c"]] = line_charging
    if shunt is not None:
        last = branch.index[-1]
        branch.loc[last, "type"] = "transformer"
        # a transformer has no mutual coupling between phases
        branch.loc[last, ["r_ab", "r_ac", "r_bc", "x_ab", "x_ac", "x_bc"]] = 0.0
        for phase in PHASES:
            branch.loc[last, [f"g_sh_{phase}", f"b_sh_{phase}"]] = shunt
    if reg_taps is not None:
        reg[["tap_a", "tap_b", "tap_c"]] = reg_taps
    return Case(
        branch,
        bus,
        _append_row(conv.gen_data, gen_row(**gen)) if gen else conv.gen_data,
        _append_row(conv.cap_data, cap_row(**cap)) if cap else conv.cap_data,
        reg,
        pd.DataFrame([bat_row(**bat)]) if bat else None,
        schedules,
        n_steps=n_steps,
    )


def _append_row(table: pd.DataFrame, row: dict) -> pd.DataFrame:
    return pd.concat([table, pd.DataFrame([row]).reindex(columns=table.columns)])


def gen_row(
    p: float,
    q: float = 0.0,
    control: str = "",
    s_max: float = 1.0,
    q_limit: float = 1.0,
) -> dict:
    """Three-phase generator at the load bus; ``p`` and ``q`` are per phase (pu)."""
    row = {"id": LOAD_BUS, "name": str(LOAD_BUS), "phases": "abc", "primary_phase": ""}
    row.update(control_variable=control, gen_shape="")
    for phase in PHASES:
        row.update({f"p_{phase}": p, f"q_{phase}": q, f"s_{phase}_max": s_max})
        row.update({f"q_{phase}_max": q_limit, f"q_{phase}_min": -q_limit})
    for phase in ("s1", "s2"):
        row.update({f"p_{phase}": 0.0, f"q_{phase}": 0.0, f"s_{phase}_max": 0.0})
        row.update({f"q_{phase}_max": 0.0, f"q_{phase}_min": 0.0})
    return row


def cap_row(q: float) -> dict:
    """Three-phase capacitor at the load bus; ``q`` pu per phase at unit voltage."""
    return {
        "id": LOAD_BUS,
        "name": "cap",
        "q_a": q,
        "q_b": q,
        "q_c": q,
        "phases": "abc",
    }


def bat_row(s_max: float, energy_capacity: float, efficiency: float = 1.0) -> dict:
    """Three-phase P-controlled battery; ``s_max`` is the device total (pu)."""
    return {
        "id": LOAD_BUS,
        "name": "bat",
        "s_max": s_max,
        "phases": "abc",
        "energy_capacity": energy_capacity,
        "min_soc": 0.0,
        "max_soc": 1.0,
        "start_soc": 0.5,
        "charge_efficiency": efficiency,
        "discharge_efficiency": efficiency,
        "control_variable": "P",
    }


# ------------------------------------------------------- solving and comparing


@dataclass
class Replay:
    """One LinDist OPF with its FBS and OpenDSS replays."""

    case: Case
    opf: PowerFlowResult
    fbs: PowerFlowResult
    opendss: PowerFlowResult


def solve_and_replay(case: Case, objective: str = "loss_min", **run) -> Replay:
    opf = case.run_opf(objective, wrapper="pyomo", formulation="lindist", **run)
    assert opf.converged
    with tempfile.TemporaryDirectory() as scratch, contextlib.chdir(scratch):
        # OpenDSS writes monitor files into the working directory
        opendss = case.run_pf(solver="opendss", opf_result=opf)
    return Replay(case, opf, case.run_pf(opf_result=opf), opendss)


def table_difference(first: pd.DataFrame, second: pd.DataFrame) -> float:
    """Largest absolute a, b, c difference of two result tables, rows matched on keys."""
    keys = [key for key in ("t", "id", "fb", "tb") if key in first and key in second]
    one = first.set_index(keys)[PHASES].sort_index()
    two = second.set_index(keys)[PHASES].sort_index()
    assert one.index.equals(two.index), "tables describe different rows"
    return float(np.nanmax((one - two).abs().to_numpy()))


def phase_values(table: pd.DataFrame, key_value, key: str = "id", t: int = 0):
    """The a, b, c values of the one row of ``table`` with ``key == key_value`` at ``t``."""
    rows = table[(table[key] == key_value) & (table["t"] == t)]
    assert len(rows) == 1, f"expected one row for {key}={key_value}, t={t}"
    return rows[PHASES].to_numpy(dtype=float)[0]


def assert_references_agree(
    run: Replay,
    lindist_voltage: float,
    opendss_voltage: float = 2e-5,
    opendss_flow: Optional[float] = 1e-4,
) -> None:
    """(a) LinDist against the FBS replay, (b) FBS against the OpenDSS replay.

    ``opendss_flow=None`` skips the flow comparison for tests that make it
    themselves, with a correction for a known OpenDSS reporting difference.
    """
    assert table_difference(run.opf.voltages, run.fbs.voltages) < lindist_voltage
    assert table_difference(run.fbs.voltages, run.opendss.voltages) < opendss_voltage
    if opendss_flow is not None:
        for flows in ("active_power_flows", "reactive_power_flows"):
            error = table_difference(
                getattr(run.fbs, flows), getattr(run.opendss, flows)
            )
            assert error < opendss_flow


def voltage(result: PowerFlowResult, bus: int = LOAD_BUS, t: int = 0) -> np.ndarray:
    return phase_values(result.voltages, bus, t=t)


def schedule(load_multipliers: list[float]) -> pd.DataFrame:
    """Load multiplier per time step (bus loads use the ``default`` shape)."""
    steps = list(range(len(load_multipliers)))
    return pd.DataFrame({"time": steps, "default": load_multipliers, "PV": 1.0})


# ------------------------------------------------------------------ the tests


def test_load_cvr():
    """p = p0 (1 + cvr_p/2 (v^2 - 1)) and q likewise with cvr_q."""
    run = solve_and_replay(build_case(cvr=(1.5, 3.0)))
    assert_references_agree(
        run, lindist_voltage=1.2e-3, opendss_voltage=3e-5, opendss_flow=5e-4
    )
    bus = run.case.bus_data.set_index("id").loc[LOAD_BUS]
    v2 = voltage(run.opf) ** 2
    assert (v2 < 1).all()  # below nominal, so CVR acts
    for frame, nominal, cvr in (
        (run.opf.active_power_loads, bus["pl_a"], bus["cvr_p"]),
        (run.opf.reactive_power_loads, bus["ql_a"], bus["cvr_q"]),
    ):
        expected = nominal * (1 + cvr / 2 * (v2 - 1))
        assert np.abs(phase_values(frame, LOAD_BUS) - expected).max() < EXACT


def _fixed_setpoint(run):
    assert phase_values(run.opf.active_power_generation, 3) == pytest.approx(0.3)
    assert phase_values(run.opf.reactive_power_generation, 3) == pytest.approx(0.1)


def _q_control_is_limited_by_the_rating(run):
    """p stays at 0.3; loss_min wants more Q than fits, so q = sqrt(s^2 - p^2)."""
    q = phase_values(run.opf.reactive_power_generation, 3)
    assert phase_values(run.opf.active_power_generation, 3) == pytest.approx(0.3)
    assert q == pytest.approx(np.sqrt(0.32**2 - 0.3**2), abs=BINDING)


def _p_control_curtails_to_hold_v_max(run):
    p = phase_values(run.opf.active_power_generation, 3)
    assert (p > 0.1).all() and (p < 1.4).all()  # partly curtailed from 1.5
    assert phase_values(run.opf.reactive_power_generation, 3) == pytest.approx(0.0)
    assert voltage(run.opf) == pytest.approx(1.0, abs=BINDING)  # v_max binds


def _pq_control_stays_on_the_rating_circle(run):
    p = phase_values(run.opf.active_power_generation, 3)
    q = phase_values(run.opf.reactive_power_generation, 3)
    assert (p <= 0.4 + EXACT).all()
    assert p**2 + q**2 == pytest.approx(0.42**2, abs=BINDING)


@pytest.mark.parametrize(
    "case_args, objective, run_args, lindist_voltage, relation",
    [
        pytest.param(
            dict(gen=dict(p=0.3, q=0.1)),
            "loss_min",
            {},
            3e-4,
            _fixed_setpoint,
            id="fixed",
        ),
        pytest.param(
            dict(gen=dict(p=0.3, s_max=0.32, control="Q")),
            "loss_min",
            {},
            3e-4,
            _q_control_is_limited_by_the_rating,
            id="q_control",
        ),
        pytest.param(
            dict(gen=dict(p=1.5, s_max=2.0, control="P"), v_limits=(0.9, 1.0)),
            "curtail_min",
            {},
            2e-3,
            _p_control_curtails_to_hold_v_max,
            id="p_control_curtailment",
        ),
        pytest.param(
            dict(gen=dict(p=0.4, s_max=0.42, control="PQ")),
            "loss_min",
            dict(circular_constraints=True),
            1e-4,
            _pq_control_stays_on_the_rating_circle,
            id="pq_control",
        ),
    ],
)
def test_generator_control_modes(
    case_args, objective, run_args, lindist_voltage, relation
):
    run = solve_and_replay(build_case(**case_args), objective, **run_args)
    assert_references_agree(run, lindist_voltage)
    relation(run)


@pytest.mark.parametrize(
    "case_args, run_args, expected_state, lindist_voltage",
    [
        pytest.param(dict(cap=dict(q=0.3)), {}, 1, 1.2e-3, id="fixed"),
        pytest.param(
            # without the capacitor bus 3 is at 0.970 < v_min: it must switch on
            dict(cap=dict(q=0.3), v_limits=(0.975, 1.5)),
            dict(control_capacitors=True, **MI),
            1,
            1.2e-3,
            marks=needs_highs,
            id="switched_on",
        ),
        pytest.param(
            # light load: the capacitor would push bus 3 above v_max: it must stay off
            dict(cap=dict(q=0.3), load_scale=0.05, v_limits=(0.9, 1.0)),
            dict(control_capacitors=True, **MI),
            0,
            1e-4,
            marks=needs_highs,
            id="switched_off",
        ),
    ],
)
def test_capacitor_fixed_and_switched(
    case_args, run_args, expected_state, lindist_voltage
):
    """Q = q u v^2, and the state the OPF chose is the one FBS and OpenDSS used."""
    run = solve_and_replay(build_case(**case_args), **run_args)
    assert_references_agree(run, lindist_voltage, opendss_flow=1e-4)
    state = np.full(3, expected_state)
    if "control_capacitors" in run_args:
        assert phase_values(run.opf.u_caps, LOAD_BUS) == pytest.approx(state)
        assert phase_values(run.opendss.u_caps, LOAD_BUS) == pytest.approx(state)
    q_cap = phase_values(run.opf.capacitor_reactive_power, LOAD_BUS)
    assert q_cap == pytest.approx(0.3 * state * voltage(run.opf) ** 2, abs=EXACT)
    dss_q_cap = phase_values(run.opendss.capacitor_reactive_power, LOAD_BUS)
    assert dss_q_cap == pytest.approx(0.3 * state * voltage(run.opendss) ** 2, abs=1e-4)


def test_battery_limits_and_soc_dynamics():
    """Charges at the light first step, discharges at the peak; losses 10 % each way."""
    run = solve_and_replay(
        build_case(
            bat=dict(s_max=0.45, energy_capacity=1.0, efficiency=0.9),
            schedules=schedule([0.4, 0.8, 1.0, 0.6]),
            n_steps=4,
        )
    )
    assert_references_agree(run, lindist_voltage=1e-3, opendss_voltage=2e-5)
    result, bat = run.opf, run.case.bat_data.iloc[0]
    charge = result.p_charge.sort_values("t")["value"].to_numpy()
    discharge = result.p_discharge.sort_values("t")["value"].to_numpy()
    soc = result.soc.sort_values("t")["value"].to_numpy()
    stored = 0.9 * charge - discharge / 0.9
    previous = np.r_[bat["start_soc"], soc[:-1]]
    assert np.abs(bat["energy_capacity"] * (soc - previous) - stored).max() < EXACT
    for power in (charge, discharge):
        assert power.min() > -EXACT and power.max() < bat["s_max"] + EXACT
    assert soc.min() > bat["min_soc"] - EXACT and soc.max() < bat["max_soc"] + EXACT
    assert discharge.max() == pytest.approx(bat["s_max"], abs=BINDING)  # limit binds
    assert charge.max() > 0.1 and np.minimum(charge, discharge).max() < 1e-5
    # the net power splits equally over the phases and OpenDSS delivers it
    dispatch = result.battery_active_power.sort_values("t")[PHASES].to_numpy()
    assert dispatch == pytest.approx(
        np.tile((discharge - charge)[:, None] / 3, 3), abs=EXACT
    )
    dss_dispatch = run.opendss.battery_active_power.sort_values("t")[PHASES]
    assert dss_dispatch.to_numpy() == pytest.approx(dispatch, abs=1e-4)
    assert np.abs(result.battery_reactive_power[PHASES].to_numpy()).max() < EXACT


@pytest.mark.parametrize(
    "case_args, run_args, lindist_voltage",
    [
        pytest.param(
            dict(dss_file="test_reg/main.dss", reg_taps=4), {}, 3.5e-4, id="fixed_tap"
        ),
        pytest.param(
            # the limits leave exactly one tap (+2) feasible: bus 3 needs v >= 0.995
            # (tap 1 gives 0.991) and bus 2 needs v <= 1.015 (tap 3 gives 1.019)
            dict(dss_file="test_reg/main.dss", reg_taps=0, v_limits=(0.995, 1.015)),
            dict(control_regulators=True, **MI),
            3.5e-4,
            marks=needs_highs,
            id="tap_control",
        ),
    ],
)
def test_regulator_fixed_and_tap_control(case_args, run_args, lindist_voltage):
    """v2_reg = (1 + tap * step)^2 v2_from, step = 0.2 / 32, and OpenDSS runs the same tap."""
    expected_tap = 2 if run_args else 4
    run = solve_and_replay(build_case(**case_args), **run_args)
    assert_references_agree(run, lindist_voltage)
    model = run.opf.model
    assert len(model.reg_phase_set) == 3
    for fb, tb, phase in model.reg_phase_set:
        v2_reg = pyo.value(model.v2_reg[fb, tb, phase, 0])
        v2_from = pyo.value(model.v2[fb, phase, 0])
        ratio = 1 + expected_tap * 0.00625
        assert v2_reg == pytest.approx(ratio**2 * v2_from, abs=EXACT)
    if run_args:
        assert phase_values(run.opf.reg_taps, 2, key="tb") == pytest.approx(2)
        assert phase_values(run.opendss.reg_taps, 2, key="tb") == pytest.approx(2)
    assert voltage(run.opf, 2) == pytest.approx(1 + 0.00625 * expected_tap, abs=3e-3)


def test_line_charging():
    """Each branch end carries (b/2) v^2 of Q; OpenDSS flows include the from-end half."""
    half_b = 0.05 / 2
    run = solve_and_replay(build_case(line_charging=0.05))
    assert_references_agree(run, lindist_voltage=1.5e-3, opendss_flow=None)
    # LinDist is lossless: bus 3 sees one branch end, bus 2 sees two
    q_12, q_23 = (
        phase_values(run.opf.reactive_power_flows, tb, key="tb") for tb in (2, 3)
    )
    v2 = {bus: voltage(run.opf, bus) ** 2 for bus in (2, 3)}
    load_q = run.case.bus_data.set_index("id")["ql_a"][LOAD_BUS]
    assert q_23 == pytest.approx(load_q - half_b * v2[3], abs=EXACT)
    assert q_12 - q_23 == pytest.approx(-2 * half_b * v2[2], abs=EXACT)
    # FBS flows leave the from-end half at the bus; OpenDSS includes it
    for tb, from_bus in ((2, 1), (3, 2)):
        fbs = phase_values(run.fbs.reactive_power_flows, tb, key="tb")
        dss = phase_values(run.opendss.reactive_power_flows, tb, key="tb")
        expected = fbs - half_b * voltage(run.fbs, from_bus) ** 2
        assert np.abs(dss - expected).max() < 2e-4
    assert (
        table_difference(run.fbs.active_power_flows, run.opendss.active_power_flows)
        < 2e-4
    )


def test_transformer_shunt():
    """The shunt draws g v^2 and b v^2 at the from-bus; OpenDSS flows include it."""
    g, b = 0.002, 0.004
    run = solve_and_replay(build_case(shunt=(g, b), line_charging=0.0))
    assert_references_agree(
        run, lindist_voltage=3e-3, opendss_voltage=5e-4, opendss_flow=None
    )
    v2 = voltage(run.opf, 2) ** 2
    for flows, draw in (("active_power_flows", g), ("reactive_power_flows", b)):
        p_in, p_out = (
            phase_values(getattr(run.opf, flows), tb, key="tb") for tb in (2, 3)
        )
        assert p_in - p_out == pytest.approx(draw * v2, abs=EXACT)  # LinDist balance
        fbs = phase_values(getattr(run.fbs, flows), 3, key="tb")
        dss = phase_values(getattr(run.opendss, flows), 3, key="tb")
        assert np.abs(dss - (fbs + draw * voltage(run.fbs, 2) ** 2)).max() < 1e-4
