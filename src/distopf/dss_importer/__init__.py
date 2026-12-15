"""
OpenDSS to CSV converter.

This module converts OpenDSS (.dss) files to the CSV format used by DistOPF.
OpenDSS is EPRI's open-source distribution system simulator.

Main Classes
------------
DSSToCSVConverter : Convert OpenDSS model to DistOPF CSV format
GadDSSToCSVConverter : Convert OpenDSS model to a device-level ``GadCase``
    (see ``distopf/gad_models/readme.md``)

GAD writer and validation chain
-------------------------------
gad_case_to_dss, run_opendss_gad : write / solve a ``GadCase`` in OpenDSS
conversion_error (L1), fbs_vs_opendss (L2), opf_vs_fbs (L3),
compare_power_flows, PowerFlowError : error metrics of the validation chain

Supported Elements
------------------
- Line (with LineCode or geometry)
- Transformer (2-winding)
- RegControl (voltage regulators)
- Capacitor (fixed and switched)
- Load (various models)
- Generator
- PVSystem
- Storage

Example
-------
>>> from distopf.dss_importer import DSSToCSVConverter
>>> converter = DSSToCSVConverter("Master.dss")
>>> # Access converted data
>>> branch_data = converter.branch_data
>>> bus_data = converter.bus_data
>>> gen_data = converter.gen_data

Notes
-----
- Requires `opendssdirect.py` package
- Import is lazy-loaded to avoid slow startup
- Some OpenDSS features not fully supported (see limitations)

Limitations
-----------
- Only 2-winding transformers supported
- Some load models approximated
- Mutual coupling between lines not supported

See Also
--------
distopf.cim_importer : CIM XML format converter
distopf.create_case : High-level case creation (auto-detects format)
"""

from .dss_to_csv_converter import DSSToCSVConverter, load_dss_model
from .gad_csv_to_dss_converter import gad_case_to_dss, run_opendss_gad
from .gad_dss_to_csv_converter import GadDSSToCSVConverter
from .validation import (
    PowerFlowError,
    compare_power_flows,
    conversion_error,
    fbs_vs_opendss,
    opf_vs_fbs,
)

__all__ = [
    "DSSToCSVConverter",
    "GadDSSToCSVConverter",
    "PowerFlowError",
    "compare_power_flows",
    "conversion_error",
    "fbs_vs_opendss",
    "gad_case_to_dss",
    "load_dss_model",
    "opf_vs_fbs",
    "run_opendss_gad",
]
