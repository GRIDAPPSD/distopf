# ieee123_eens

IEEE 123-bus feeder converted from `cases/dss/ieee123_dss/IEEE123Master.dss` for
reliability (EENS) studies.

- Bus coordinates from `BusCoords.dat`.
- Tie switches Sw7 (151-300) and Sw8 (54-94) are opened before conversion, as in
  `Run_IEEE123Bus.DSS`, so they appear in `branch_data.csv` with status `OPEN`.
  DistOPF drops OPEN rows when building a case; read the CSV directly to use them.
- `branch_data.length` is in km. The DSS file sets no length unit; IEEE 123
  lengths are kft and were converted with 0.3048 km/kft.
- PV and schedules are copied from `ieee123_bat`, matched by bus name; its
  batteries are not.
- One battery per zone with load, none in zone 1 (substation) or zone 6
  (61s/610, no load). With P the zone's peak load: power `s_max` = 1.2 P, so
  it can also help other zones, and energy = 4 h * P, both rounded up to
  10 kW / 10 kWh. SOC limits 0-1 and start SOC 0.5 (fractions of
  `energy_capacity`), efficiencies 0.93, phases abc, P control. Each sits on
  the zone's three-phase bus with the smallest load-weighted hop distance to
  the zone's loads, excluding switch ends:

  | zone | bus | load (kW) | s_max (kW) | energy (kWh) |
  |------|-----|-----------|------------|--------------|
  | 2    | 8   | 760       | 920        | 3050         |
  | 3    | 64  | 550       | 670        | 2210         |
  | 4    | 76  | 1105      | 1330       | 4430         |
  | 5    | 105 | 320       | 390        | 1290         |
  | 7    | 47  | 755       | 910        | 3030         |

  Built by `scratch/eens/build_ieee123_eens.py`.
- Regulator taps come from the full-load OpenDSS solution, so OPF with the 0.6
  load schedule is voltage-infeasible without retuning taps.
