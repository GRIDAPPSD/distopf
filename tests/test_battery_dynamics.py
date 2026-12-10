"""Battery SOC dynamics and power limits, identical in all three model families.

Also checks the SOC unit handoff between temporal-decomposition steps.

``soc`` is a fraction of ``energy_capacity``, so each step must satisfy
``energy_capacity * (soc[t] - soc[t-1]) == eta_c*dt*p_charge - dt/eta_d*p_discharge``,
and the device-total charge/discharge power is bounded by the full ``s_max``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import distopf as opf
from distopf import cvxpy_models, cvxpy_models_performance, pyomo_models
from distopf.distributed.temporal.utils import (
    build_timestep_cases,
    update_bat_start_soc,
)
from distopf.pyomo_models.common.device_data import InfeasibleCaseError
from distopf.pyomo_models.common.objectives import set_objective as pyomo_set_objective
from distopf.pyomo_models.devices.battery import simultaneous_charge_discharge_message
from distopf.results import PowerFlowResult


def full_discharge_case():
    """ieee123_bat (two 3-phase batteries) discharging at full s_max for 2 steps."""
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_bat", n_steps=2)
    case.bat_data["control_variable"] = ""  # fixed P and Q
    case.bat_data["p"] = case.bat_data["s_max"]
    case.bat_data["start_soc"] = 1.0
    return case


def solve_pyomo(case, **config):
    model = pyomo_models.create_lindist_model(case, **config)
    pyomo_set_objective(model, pyomo_models.loss_objective_rule)
    return pyomo_models.solve(model)


def solve_cvxpy(package):
    def _solve(case, **config):
        model = package.create_lindist_model(case, **config)
        package.set_objective(model, package.loss_objective_rule)
        return package.solve(model)

    return _solve


FAMILIES = [
    pytest.param(solve_pyomo, id="pyomo"),
    pytest.param(solve_cvxpy(cvxpy_models_performance), id="cvxpy_performance"),
    pytest.param(solve_cvxpy(cvxpy_models), id="cvxpy_scalar", marks=pytest.mark.slow),
]


def device_values(frame, device):
    return frame[frame.device_name == device].sort_values("t")["value"].to_numpy()


@pytest.mark.parametrize("solve", FAMILIES)
def test_storage_scales_with_energy_capacity_and_reaches_full_rating(solve):
    case = full_discharge_case()
    result = solve(case)
    for index, row in enumerate(case.bat_data.itertuples()):
        device = f"bat_{index}"
        soc = device_values(result.soc, device)
        p_charge = device_values(result.p_charge, device)
        p_discharge = device_values(result.p_discharge, device)

        # The full device rating (not s_max / n_phases) is reachable.
        np.testing.assert_allclose(p_discharge, row.s_max, atol=1e-6)

        previous = np.concatenate([[row.start_soc], soc[:-1]])
        energy_in = (
            row.charge_efficiency * case.delta_t * p_charge
            - case.delta_t / row.discharge_efficiency * p_discharge
        )
        np.testing.assert_allclose(
            row.energy_capacity * (soc - previous), energy_in, atol=1e-6
        )


@pytest.mark.parametrize(
    "backend, soc_value, expected", [(None, 0.25, 0.25), ("matrix_bess", 0.3, 0.25)]
)
def test_temporal_start_soc_handoff_units(backend, soc_value, expected):
    """Pyomo/CVXPY soc is already a fraction; matrix_bess soc is energy."""
    case = full_discharge_case()
    cases = build_timestep_cases(case)
    row = case.bat_data.iloc[0]  # energy_capacity 1.2
    soc = pd.DataFrame({"id": [row["id"]], "t": [0], "value": [soc_value]})
    results = [PowerFlowResult(soc=soc, backend=backend), PowerFlowResult()]
    update_bat_start_soc(cases, results)
    start = cases[1].bat_data.loc[cases[1].bat_data["id"] == row["id"], "start_soc"]
    assert start.iloc[0] == pytest.approx(expected)


# Simultaneous charge and discharge warning ----------------------------------


def test_simultaneous_message_none_without_overlap():
    p_charge = np.array([[0.2, 0.0], [0.0, 1e-7]])
    p_discharge = np.array([[0.0, 0.3], [0.1, 1e-7]])  # 1e-7: solver noise
    assert (
        simultaneous_charge_discharge_message(
            ["b1", "b2"], [0, 1], p_charge, p_discharge
        )
        is None
    )


def test_simultaneous_message_reports_count_and_largest():
    p_charge = np.array([[0.2, 0.05], [0.4, 0.0]])
    p_discharge = np.array([[0.1, 0.0], [0.3, 0.0]])
    message = simultaneous_charge_discharge_message(
        ["b1", "b2"], [5, 6], p_charge, p_discharge
    )
    assert "2 device-step(s)" in message
    assert "0.3 on 'b2' at t=5" in message


@pytest.mark.parametrize("wrapper", ["pyomo", "cvxpy"])
def test_run_opf_warns_on_simultaneous_charge_discharge(wrapper):
    # Fixed P constrains only p_discharge - p_charge, so the parts can overlap.
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_bat")
    case.bat_data["p"] = -0.1
    with pytest.warns(UserWarning, match="charging and discharging"):
        case.run_opf("loss_min", bat_control="Q", wrapper=wrapper)


@pytest.mark.parametrize("wrapper", ["pyomo", "cvxpy"])
def test_run_opf_no_warning_when_overlap_impossible(wrapper):
    case = full_discharge_case()  # discharging at full s_max: p_charge must be 0
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*charging and discharging.*")
        case.run_opf("loss_min", wrapper=wrapper)


# Inverter limits (same logic as generators, all four quadrants) ---------------


def per_phase(frame):
    return frame[["a", "b", "c"]].to_numpy()


def controlled_case(mode, p=0.0):
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_bat")
    case.bat_data["control_variable"] = mode
    case.bat_data["p"] = p
    return case


@pytest.mark.parametrize("solve", FAMILIES)
def test_q_mode_reactive_power_fits_rating_left_by_fixed_p(solve):
    case = controlled_case("Q", p=-0.2)  # charging, fixed
    result = solve(case)
    s_phase = case.bat_data["s_max"].to_numpy()[:, None] / 3
    cap = np.sqrt(s_phase**2 - (0.2 / 3) ** 2)
    q = np.abs(per_phase(result.q_bat))
    assert np.all(q <= cap + 1e-6)
    assert np.isclose(q, cap, atol=1e-4).any()  # the loss objective drives Q to the limit


@pytest.mark.parametrize("solve", FAMILIES)
def test_pq_octagon_covers_all_four_quadrants(solve):
    case = controlled_case("PQ")
    result = solve(case, circular_constraints=False)
    s_phase = case.bat_data["s_max"].to_numpy()[:, None] / 3
    p, q = per_phase(result.p_bat), per_phase(result.q_bat)
    c = np.sqrt(2) - 1
    sides = [(c, 1), (1, c), (1, -c), (c, -1), (-c, 1), (-1, c), (-1, -c), (-c, -1)]
    load = np.max([a * p + b * q for a, b in sides], axis=0)
    assert np.all(load <= s_phase + 1e-6)
    assert np.isclose(load, s_phase, atol=1e-4).any()  # the limit binds


@pytest.mark.parametrize(
    "mode, column, value, message",
    [
        ("Q", "p", -0.5, "exceeds s_max"),
        ("P", "q", 0.5, "outside"),
    ],
)
def test_fixed_setpoint_outside_rating_is_infeasible(mode, column, value, message):
    case = controlled_case(mode)
    case.bat_data["s_max"] = 0.4
    case.bat_data[column] = value  # above the 0.4 rating
    with pytest.raises(InfeasibleCaseError, match=message):
        pyomo_models.create_lindist_model(case)
