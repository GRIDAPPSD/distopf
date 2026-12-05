"""Battery SOC dynamics and power limits, identical in all three model families.

Also checks the SOC unit handoff between temporal-decomposition steps.

``soc`` is a fraction of ``energy_capacity``, so each step must satisfy
``energy_capacity * (soc[t] - soc[t-1]) == eta_c*dt*p_charge - dt/eta_d*p_discharge``,
and the device-total charge/discharge power is bounded by the full ``s_max``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import distopf as opf
from distopf import cvxpy_models, cvxpy_models_performance, pyomo_models
from distopf.distributed.temporal.utils import (
    build_timestep_cases,
    update_bat_start_soc,
)
from distopf.pyomo_models.common.objectives import set_objective as pyomo_set_objective
from distopf.results import PowerFlowResult


def full_discharge_case():
    """ieee123_bat (two 3-phase batteries) discharging at full s_max for 2 steps."""
    case = opf.create_case(opf.CASES_DIR / "csv" / "ieee123_bat", n_steps=2)
    case.bat_data["control_variable"] = ""  # fixed P and Q
    case.bat_data["p"] = case.bat_data["s_max"]
    case.bat_data["start_soc"] = 1.0
    return case


def solve_pyomo(case):
    model = pyomo_models.create_lindist_model(case)
    pyomo_set_objective(model, pyomo_models.loss_objective_rule)
    return pyomo_models.solve(model)


def solve_cvxpy(package):
    def _solve(case):
        model = package.create_lindist_model(case)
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
