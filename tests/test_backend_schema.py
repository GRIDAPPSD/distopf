"""Result tables from every backend share the same row keys and name types.

Guards against backends drifting apart, e.g. FBS naming generators by their
device name as integers while OPF used the bus name as a string.
"""

import pytest

import distopf as opf

# (attribute, key columns that identify a row)
_TABLES = [
    ("voltages", ["id", "name"]),
    ("active_power_flows", ["fb", "tb", "from_name", "to_name"]),
    ("active_power_generation", ["id", "name"]),
]


def _results(case_name):
    case = opf.create_case(opf.CASES_DIR / "csv" / case_name)
    control = "PQ" if len(case.gen_data) else ""
    return {
        "pyomo": case.run_opf("loss_min", control_variable=control, wrapper="pyomo"),
        "matrix": case.run_opf("loss_min", control_variable=control, wrapper="matrix"),
        "cvxpy": case.run_opf("loss_min", control_variable=control, wrapper="cvxpy"),
        "fbs": case.run_pf(),
        "opendss": case.run_pf(solver="opendss"),
    }


@pytest.mark.parametrize("case_name", ["ieee13", "ieee123_30der"])
def test_backends_share_row_keys_and_name_types(case_name):
    results = _results(case_name)
    reference_label, reference = "pyomo", results["pyomo"]
    for attr, keys in _TABLES:
        expected = getattr(reference, attr)
        if expected is None or len(expected) == 0:
            continue
        expected_keys = expected[keys].drop_duplicates().sort_values(keys[:2])
        for label, result in results.items():
            table = getattr(result, attr)
            assert table is not None, f"{label} has no {attr}"
            got = table[keys].drop_duplicates().sort_values(keys[:2])
            assert got.reset_index(drop=True).equals(
                expected_keys.reset_index(drop=True)
            ), f"{label} {attr} rows differ from {reference_label}"
            for column in keys:
                if "name" in column:
                    assert table[column].dtype == object, f"{label} {attr}.{column}"
