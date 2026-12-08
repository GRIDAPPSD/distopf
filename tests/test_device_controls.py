"""gen_control / bat_control arguments and the deprecated control_variable.

``run_opf(gen_control=..., bat_control=...)`` applies to one run and leaves the
case unchanged; ``case.modify(...)`` changes the case. ``control_variable``
still works in both places but emits a DeprecationWarning.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import distopf as opf


@pytest.fixture
def case():
    return opf.create_case(opf.CASES_DIR / "csv" / "ieee123_bat")


def test_run_opf_controls_apply_to_one_run_only(case):
    gen_before = case.gen_data["control_variable"].copy()
    bat_before = case.bat_data["control_variable"].copy()
    case.bat_data["p"] = -0.1  # charging setpoint, used when P is fixed

    # "Q": P is fixed at bat_data.p and only Q is optimized. Only the net
    # p_discharge - p_charge is fixed, so the two may overlap (and warn).
    with pytest.warns(UserWarning, match="charging and discharging"):
        result = case.run_opf("loss_min", gen_control="Q", bat_control="Q")

    net_p = result.battery_active_power[["a", "b", "c"]].sum(axis=1)
    np.testing.assert_allclose(net_p, -0.1, atol=1e-6)
    assert case.gen_data["control_variable"].equals(gen_before)
    assert case.bat_data["control_variable"].equals(bat_before)


def test_run_opf_gen_control_matches_modify(case):
    per_run = case.run_opf("loss_min", gen_control="Q")
    modified = case.copy().modify(gen_control="q")  # case-insensitive
    assert set(modified.gen_data["control_variable"]) == {"Q"}
    persistent = modified.run_opf("loss_min")
    assert per_run.objective_value == pytest.approx(persistent.objective_value)


def test_modify_sets_battery_control(case):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        case.modify(bat_control="PQ")
    assert set(case.bat_data["control_variable"]) == {"PQ"}


def test_run_opf_control_variable_is_deprecated_but_unchanged(case):
    with pytest.warns(DeprecationWarning, match="gen_control") as record:
        case.run_opf("loss_min", control_variable="Q")
    assert record[0].filename == __file__  # points at the caller
    # Legacy behavior is kept: the case's gen_data is changed.
    assert set(case.gen_data["control_variable"]) == {"Q"}


def test_modify_control_variable_is_deprecated_but_unchanged(case):
    with pytest.warns(DeprecationWarning, match="gen_control") as record:
        case.modify(control_variable="P")
    assert record[0].filename == __file__
    assert set(case.gen_data["control_variable"]) == {"P"}


@pytest.mark.parametrize("method", ["run_opf", "modify"])
def test_control_variable_and_gen_control_together_raise(case, method):
    call = getattr(case, method)
    args = ("loss_min",) if method == "run_opf" else ()
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="not both"):
        call(*args, control_variable="Q", gen_control="Q")


@pytest.mark.parametrize("argument", ["gen_control", "bat_control"])
def test_unknown_control_mode_raises(case, argument):
    with pytest.raises(ValueError, match=argument):
        case.modify(**{argument: "X"})
    with pytest.raises(ValueError, match=argument):
        case.run_opf("loss_min", **{argument: "X"})
    assert not np.any(case.gen_data["control_variable"] == "X")
