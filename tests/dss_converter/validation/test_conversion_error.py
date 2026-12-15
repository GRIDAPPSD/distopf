"""L1 harness: FBS on the converted model vs OpenDSS on the original model.

``BASELINE`` holds the errors of the current (old) converter, measured on
2026-11-20. A new converter must stay within ``err_old + 1e-6`` of these, so a
test failing here means the conversion or FBS changed. Update the numbers
only for a deliberate change, never to silence a failure.

smartds_small was re-baselined on 2026-12-10, when the harness started to
convert from the OpenDSS solution at step ``t`` instead of the initial
snapshot solve (needed for Model=3 generators): the old converter reads the
PVSystem ``kvar`` of the current solution, which is 0 in the snapshot and the
``pf=-0.95`` value at t=36, so max_dv fell from 8.3e-3 to 1.9e-4 and max_dq
from 1.1e-2 to 3.6e-4.

Several baselines are large because of known gaps in the old converter or in
FBS, not because the harness is loose:

* ieee123_30der: ~4e-4 pu voltage error from the FBS linear CVR and line model.
* ieee9500: the 115/69 kV delta substation transformer mixes phases, which
  FBS cannot represent. Source P is split differently per phase (0.23 pu) and
  the worst voltage error (2e-2 pu) is on 480 V DER buses.

The GAD converter (``converter="gad"``) is required to be no worse than the old
one on every model (``err_gad <= err_old + 1e-6``), both computed in one test.
"""

import pytest

from distopf import CASES_DIR
from distopf.dss_importer.validation import PowerFlowError, conversion_error

DSS = CASES_DIR / "dss"
HEADROOM = 1.2  # allowed growth over the recorded baseline

# Closed in the model but normally open in IEEE 123; FBS needs a radial network.
IEEE123_TIES = ("Line.sw7", "Line.sw8")

MODELS = {
    "ieee123_30der": (DSS / "ieee123_30der" / "IEEE123Master.dss", 0, IEEE123_TIES),
    "triplex_pv": (DSS / "triplex_pv" / "triplex_pv.dss", 0, ()),
    "smartds_small": (DSS / "smartds_small" / "opendss" / "Master.dss", 36, ()),
    "ieee9500": (
        DSS / "ieee9500_dss" / "Master-unbal-initial-config.dss",
        0,
        (),
    ),
}

# Old converter + FBS vs OpenDSS (pu). n_* are exact counts and deterministic.
BASELINE = {
    "ieee123_30der": dict(
        max_dv=4.261e-4,
        mean_dv=1.750e-4,
        max_dp=1.783e-3,
        max_dq=2.025e-3,
        n_voltages=274,
        n_flows=271,
        n_unmatched_flows=4,  # the two opened tie switches
    ),
    "triplex_pv": dict(
        max_dv=7.96e-5,
        mean_dv=6.19e-5,
        max_dp=1.12e-5,
        max_dq=1.04e-5,
        n_voltages=22,
        n_flows=19,
        n_unmatched_flows=0,
    ),
    "smartds_small": dict(
        max_dv=1.919e-4,
        mean_dv=9.390e-5,
        max_dp=3.437e-4,
        max_dq=3.566e-4,
        n_voltages=195,
        n_flows=192,
        n_unmatched_flows=0,
    ),
    "ieee9500": dict(
        max_dv=2.169e-2,
        mean_dv=4.476e-4,
        max_dp=0.2309,
        max_dq=0.0859,
        n_voltages=9493,
        n_flows=9490,
        n_unmatched_flows=27,  # open switches
    ),
}


def _error(name: str) -> PowerFlowError:
    dss_file, t, open_lines = MODELS[name]
    return conversion_error(dss_file, converter="old", t=t, open_lines=open_lines)


def _assert_within_baseline(name: str, error: PowerFlowError) -> None:
    baseline = BASELINE[name]
    for metric in ("max_dv", "mean_dv", "max_dp", "max_dq"):
        value = getattr(error, metric)
        assert value == value and value < float("inf"), metric
        assert value <= baseline[metric] * HEADROOM, (metric, value, baseline[metric])
    for count in ("n_voltages", "n_flows", "n_unmatched_flows"):
        assert getattr(error, count) == baseline[count], count
    assert error.max_dv == max(error.max_dv_by_phase.values())


@pytest.fixture(autouse=True)
def _run_in_tmp_dir(tmp_path, monkeypatch):
    """OpenDSS monitors write CSV files into the working directory."""
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("name", ["ieee123_30der", "triplex_pv", "smartds_small"])
def test_old_converter_error_below_baseline(name):
    _assert_within_baseline(name, _error(name))


@pytest.mark.slow
def test_old_converter_error_below_baseline_ieee9500():
    _assert_within_baseline("ieee9500", _error("ieee9500"))


def test_error_is_deterministic():
    assert _error("triplex_pv") == _error("triplex_pv")


def test_triplex_secondary_phases_are_compared():
    error = _error("triplex_pv")
    assert {"a", "b", "c", "s1", "s2"} <= set(error.max_dv_by_phase)
    assert error.worst_phase in error.max_dv_by_phase


def test_meshed_model_is_refused():
    dss_file, t, _ = MODELS["ieee123_30der"]
    with pytest.raises(ValueError, match="not a tree"):
        conversion_error(dss_file, t=t)


def _assert_gad_no_worse_than_old(name: str) -> None:
    """L1 requirement: err_gad <= err_old + 1e-6 for every metric, same model and step."""
    dss_file, t, open_lines = MODELS[name]
    old = conversion_error(dss_file, converter="old", t=t, open_lines=open_lines)
    gad = conversion_error(dss_file, converter="gad", t=t, open_lines=open_lines)
    for metric in ("max_dv", "mean_dv", "max_dp", "max_dq"):
        assert getattr(gad, metric) <= getattr(old, metric) + 1e-6, (
            metric,
            getattr(gad, metric),
            getattr(old, metric),
        )
    # Both converters export the same buses and branches.
    for count in ("n_voltages", "n_flows", "n_unmatched_flows"):
        assert getattr(gad, count) == getattr(old, count), count


@pytest.mark.parametrize("name", ["ieee123_30der", "triplex_pv", "smartds_small"])
def test_gad_converter_error_no_worse_than_old(name):
    _assert_gad_no_worse_than_old(name)


@pytest.mark.slow
def test_gad_converter_error_no_worse_than_old_ieee9500():
    _assert_gad_no_worse_than_old("ieee9500")


# A Model=3 (voltage-regulating) generator holds b2 at 1 pu, so its Q changes
# with the load shape: [1.0, 0.3, 1.5, 0.6].
VOLTAGE_REGULATING_GENERATOR_DSS = """\
Clear
New Circuit.m3 basekv=12.47 pu=1.0 phases=3 bus1=src MVAsc3=20000 MVAsc1=21000
New Loadshape.day npts=4 interval=1 mult=[1.0 0.3 1.5 0.6]
New Linecode.lc nphases=3 units=mi
~ rmatrix=[0.3 | 0.05 0.3 | 0.05 0.05 0.3] xmatrix=[0.6 | 0.1 0.6 | 0.1 0.1 0.6]
New Line.l1 bus1=src bus2=b1 linecode=lc length=2
New Line.l2 bus1=b1 bus2=b2 linecode=lc length=2
New Load.ld bus1=b2 phases=3 kV=12.47 kW=3000 kvar=1500 model=1 yearly=day
New Generator.g bus1=b2 phases=3 kV=12.47 kW=1000 kVA=4000 model=3 Vpu=1.0
~ Maxkvar=3000 Minkvar=-3000
Set voltagebases=[12.47]
Calcv
Solve
Set stepsize=1h
"""


@pytest.mark.parametrize("converter", ["old", "gad"])
@pytest.mark.parametrize("t", [1, 2])
def test_model3_generator_q_is_taken_from_the_solution_at_step_t(
    tmp_path, converter, t
):
    """Both converters read a Model=3 generator's Q from the current solution,
    so the tables must be extracted after OpenDSS is solved at ``t``. Extracted
    from the initial snapshot solve instead, Q is off by 0.16-0.7 pu and the
    voltages by 6e-3-2.6e-2 pu; in the right order the errors are ~1e-4."""
    dss_file = tmp_path / "model3.dss"
    dss_file.write_text(VOLTAGE_REGULATING_GENERATOR_DSS)
    error = conversion_error(dss_file, converter=converter, t=t)
    assert error.max_dv < 1e-4
    assert error.max_dq < 1e-3


def test_unknown_converter_raises():
    dss_file, t, _ = MODELS["triplex_pv"]
    with pytest.raises(ValueError, match="Unknown converter"):
        conversion_error(dss_file, converter="nope", t=t)


