"""``set_current_angles``: BranchFlow angle differences ``d`` from a power flow."""

from math import radians

import pandas as pd
import pyomo.environ as pyo
import pytest

from distopf.gad_models import create_nl_branchflow_model
from distopf.gad_models.common.data import parse_phases
from distopf.gad_models.network.bfm import set_current_angles

ANGLES = {"a": -30.0, "b": -150.0, "c": 90.0, "s1": 10.0, "s2": -170.0}


@pytest.fixture
def model(gad_case):
    return create_nl_branchflow_model(gad_case)


def angles_frame(model) -> pd.DataFrame:
    """The same current angles (degrees) on every branch of ``model``."""
    branches = sorted({(fb, tb) for fb, tb, _ in model.branch_angle_phase_pair_set})
    return pd.DataFrame([{"fb": fb, "tb": tb, **ANGLES} for fb, tb in branches])


def test_d_starts_at_zero(model):
    assert all(pyo.value(model.d[key]) == 0.0 for key in model.d)


def test_d_is_the_angle_difference_in_radians(model):
    set_current_angles(model, angles_frame(model))
    for fb, tb, pair in model.branch_angle_phase_pair_set:
        first, second = parse_phases(pair)
        expected = radians(ANGLES[first] - ANGLES[second])
        assert pyo.value(model.d[fb, tb, pair]) == pytest.approx(expected), pair


def test_missing_branch_raises(model):
    with pytest.raises(KeyError):
        set_current_angles(model, angles_frame(model).iloc[1:])
