# ieee123_eens

IEEE 123-bus feeder converted from `cases/dss/ieee123_dss/IEEE123Master.dss` for
reliability (EENS) studies.

- Bus coordinates from `BusCoords.dat`.
- Tie switches Sw7 (151-300) and Sw8 (54-94) are opened before conversion, as in
  `Run_IEEE123Bus.DSS`, so they appear in `branch_data.csv` with status `OPEN`.
  DistOPF drops OPEN rows when building a case; read the CSV directly to use them.
- `branch_data.length` is in km. The DSS file sets no length unit; IEEE 123
  lengths are kft and were converted with 0.3048 km/kft.
- PV, batteries and schedules are copied from `ieee123_bat`, matched by bus name.
- Every zone with load gets one more battery, so the batteries in each zone
  cover its peak load (rounded up to 50 kW): 4 h energy rating, SOC limits
  0-1 and start SOC 0.5 (fractions of `energy_capacity`), on the most loaded
  three-phase bus without a battery. Zones 1 (substation) and 6 have no load.
- Regulator taps come from the full-load OpenDSS solution, so OPF with the 0.6
  load schedule is voltage-infeasible without retuning taps.
