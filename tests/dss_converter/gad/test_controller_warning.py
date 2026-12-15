"""The GAD converter warns once about InvControl and StorageController elements (N3).

They are not converted: the OPF decides the inverter and storage setpoints.
"""

import warnings

import pytest

from distopf.dss_importer.gad_dss_to_csv_converter import GadDSSToCSVConverter

CONTROLLED_DSS = """\
Clear
New Circuit.ctl basekv=12.47 pu=1.0 phases=3 bus1=src MVAsc3=20000 MVAsc1=21000
New Line.l1 bus1=src bus2=b1 phases=3 r1=0.1 x1=0.2 r0=0.3 x0=0.6 length=1 units=km
New Load.ld bus1=b1 phases=3 kV=12.47 kW=500 kvar=100 model=1
New PVSystem.pv1 bus1=b1 phases=3 kV=12.47 kVA=300 Pmpp=250 irradiance=1
New XYCurve.vv npts=4 Yarray=[1 1 -1 -1] Xarray=[0.5 0.95 1.05 1.5]
New InvControl.ic1 mode=VOLTVAR vvc_curve1=vv
New Storage.b1 bus1=b1 phases=3 kV=12.47 kWrated=200 kWhrated=800 kVA=220
New StorageController.sc1 element=Line.l1 modedischarge=peakshave kWtarget=400
Set voltagebases=[12.47]
Calcv
Solve
"""

PLAIN_DSS = (
    CONTROLLED_DSS.split("New XYCurve")[0] + "Set voltagebases=[12.47]\nCalcv\nSolve\n"
)


def _write(tmp_path, text):
    path = tmp_path / "model.dss"
    path.write_text(text)
    return path


def _controller_warnings(path, updates=0) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        conv = GadDSSToCSVConverter(path)
        for _ in range(updates):
            conv.update()
    return [str(w.message) for w in caught if "not converted" in str(w.message)]


def test_controllers_are_listed_in_one_warning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    messages = _controller_warnings(_write(tmp_path, CONTROLLED_DSS))
    assert len(messages) == 1
    assert "invcontrol.ic1" in messages[0]
    assert "storagecontroller.sc1" in messages[0]


def test_update_does_not_warn_again(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert len(_controller_warnings(_write(tmp_path, CONTROLLED_DSS), updates=2)) == 1


def test_no_warning_without_controllers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert _controller_warnings(_write(tmp_path, PLAIN_DSS)) == []


def test_controlled_devices_are_still_converted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.warns(UserWarning, match="not converted"):
        conv = GadDSSToCSVConverter(_write(tmp_path, CONTROLLED_DSS))
    assert list(conv.pv_data["device_name"]) == ["pvsystem.pv1"]
    assert list(conv.bat_data["device_name"]) == ["storage.b1"]
