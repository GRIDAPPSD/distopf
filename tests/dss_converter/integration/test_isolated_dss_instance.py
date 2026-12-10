"""The converters must use a private OpenDSS instance, not the process-wide one."""

from pathlib import Path

import pandas as pd
from opendssdirect import dss as global_dss

from distopf import CASES_DIR, create_case
from distopf.dss_importer.csv_to_dss_converter import run_opendss
from distopf.dss_importer.dss_to_csv_converter import DSSToCSVConverter
from distopf.dss_importer.gad_csv_to_dss_converter import run_opendss_gad
from distopf.dss_importer.gad_dss_to_csv_converter import GadDSSToCSVConverter
from distopf.gad_models.common.case import GadCase

DSS_DIR = Path(__file__).parent.parent.parent.parent / "src" / "distopf" / "cases" / "dss"
# Has regulators, capacitors and loads, so every table is exercised.
DSS_FILE = DSS_DIR / "ieee13_dss" / "IEEE13Nodeckt.dss"

OTHER_CIRCUIT = [
    "Clear",
    "New Circuit.other basekv=12.47 phases=3",
    "New Line.other_line bus1=sourcebus bus2=other_bus phases=3 length=1 units=km",
    "New Load.other_load bus1=other_bus phases=3 kv=12.47 kw=100 kvar=10",
    "Set voltagebases=[12.47]",
    "Calcvoltagebases",
    "Solve",
]


def _tables(converter: DSSToCSVConverter) -> dict[str, pd.DataFrame]:
    return {
        "branch": converter.branch_data,
        "bus": converter.bus_data,
        "gen": converter.gen_data,
        "cap": converter.cap_data,
        "reg": converter.reg_data,
    }


def _other_circuit_state() -> tuple[str, list[str]]:
    return global_dss.Circuit.Name(), list(global_dss.Circuit.AllElementNames())


def _load_other_circuit() -> tuple[str, list[str]]:
    for command in OTHER_CIRCUIT:
        global_dss.Text.Command(command)
    state = _other_circuit_state()
    assert state[0].lower() == "other"
    return state


def test_conversion_ignores_and_preserves_another_loaded_circuit():
    expected = _tables(DSSToCSVConverter(DSS_FILE))
    state_before = _load_other_circuit()

    converted = _tables(DSSToCSVConverter(DSS_FILE))

    assert _other_circuit_state() == state_before
    for name, table in expected.items():
        pd.testing.assert_frame_equal(converted[name], table, obj=name)


def test_run_opendss_ignores_and_preserves_another_loaded_circuit(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)  # OpenDSS may write output files
    case = create_case(CASES_DIR / "csv" / "ieee13")
    expected = run_opendss(case).voltages
    state_before = _load_other_circuit()

    voltages = run_opendss(case).voltages

    assert _other_circuit_state() == state_before
    pd.testing.assert_frame_equal(voltages, expected)


def _gad_tables(gad_case: GadCase) -> dict[str, pd.DataFrame]:
    return {
        name: getattr(gad_case, name)
        for name in ("branch_data", "bus_data", "schedules", "load_data", "reg_data")
    }


def test_gad_conversion_ignores_and_preserves_another_loaded_circuit():
    expected = _gad_tables(GadDSSToCSVConverter(DSS_FILE).to_gad_case())
    state_before = _load_other_circuit()

    converted = _gad_tables(GadDSSToCSVConverter(DSS_FILE).to_gad_case())

    assert _other_circuit_state() == state_before
    for name, table in expected.items():
        pd.testing.assert_frame_equal(converted[name], table, obj=name)


def test_run_opendss_gad_ignores_and_preserves_another_loaded_circuit(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)  # OpenDSS may write output files
    gad_case = GadDSSToCSVConverter(DSS_FILE).to_gad_case()
    expected = run_opendss_gad(gad_case)[0].voltages
    state_before = _load_other_circuit()

    voltages = run_opendss_gad(gad_case)[0].voltages

    assert _other_circuit_state() == state_before
    pd.testing.assert_frame_equal(voltages, expected)


def test_old_and_gad_converters_keep_separate_circuits():
    old = DSSToCSVConverter(DSS_FILE)
    gad = GadDSSToCSVConverter(DSS_DIR / "ieee13_dss" / "IEEE13Nodeckt.dss")

    assert old.dss.Circuit.Name() != gad.dss.Circuit.Name()
    assert len(old.dss.Circuit.AllBusNames()) < len(gad.dss.Circuit.AllBusNames())
