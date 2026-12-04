"""Voltage deltas and multi-run comparison metrics."""

import numpy as np
import pandas as pd
import pytest

import distopf as opf
from distopf.utils.results_comparison import (
    compare_runs,
    compute_voltage_deltas,
    same_network,
)


def _voltages(rows):
    return pd.DataFrame(rows, columns=["id", "name", "t", "a", "b", "c"])


def test_voltage_deltas_align_on_bus_and_time_step():
    v1 = _voltages([[1, "x", 0, 1.00, 1.0, 1.0], [1, "x", 1, 0.98, 1.0, 1.0]])
    # Same values, rows in a different order: no difference.
    v2 = v1.iloc[::-1].reset_index(drop=True)
    assert compute_voltage_deltas(v1, v2)["max"] == 0.0

    v3 = v1.copy()
    v3.loc[v3.t == 1, "a"] = 0.95
    deltas = compute_voltage_deltas(v1, v3)
    assert deltas["max"] == pytest.approx(0.03)
    assert deltas["per_phase"]["a"]["max"] == pytest.approx(0.03)
    assert deltas["per_phase"]["b"]["max"] == 0.0


def test_voltage_deltas_need_shared_keys():
    v1 = _voltages([[1, "x", 0, 1.0, 1.0, 1.0]])
    v2 = _voltages([[2, "y", 0, 1.0, 1.0, 1.0]])
    with pytest.raises(ValueError, match="share no id/t keys"):
        compute_voltage_deltas(v1, v2)


@pytest.fixture(scope="module")
def ieee13_runs():
    base = opf.create_case(opf.CASES_DIR / "csv" / "ieee13")
    lighter = opf.create_case(opf.CASES_DIR / "csv" / "ieee13").modify(load_mult=0.9)
    return {
        "base": base.run_opf("loss_min", control_variable=""),
        "lighter": lighter.run_opf("loss_min", control_variable=""),
    }


def test_compare_runs_differences_from_baseline(ieee13_runs):
    table = compare_runs(ieee13_runs, "base")
    assert table.loc["base"].isna().all()
    row = table.loc["lighter"]
    expected = compute_voltage_deltas(
        ieee13_runs["base"].voltages, ieee13_runs["lighter"].voltages
    )
    assert row.max_abs_dv == pytest.approx(expected["max"])
    base_p = ieee13_runs["base"].system_totals().slack_p.mean()
    lighter_p = ieee13_runs["lighter"].system_totals().slack_p.mean()
    assert row.slack_p_delta == pytest.approx(lighter_p - base_p)
    assert row.slack_p_delta_pct == pytest.approx(100 * (lighter_p - base_p) / base_p)
    assert row.slack_p_delta < 0  # less load, less substation power


def test_compare_runs_skips_voltages_on_other_networks(ieee13_runs):
    other = opf.create_case(opf.CASES_DIR / "csv" / "ieee34").run_pf()
    table = compare_runs({**ieee13_runs, "ieee34": other}, "base")
    assert np.isnan(table.loc["ieee34", "max_abs_dv"])
    assert not np.isnan(table.loc["ieee34", "slack_p_delta"])
    assert not same_network(other.case, ieee13_runs["base"].case)
    with pytest.raises(ValueError, match="Baseline"):
        compare_runs(ieee13_runs, "missing")
