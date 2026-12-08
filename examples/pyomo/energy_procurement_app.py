"""
Example: "Energy procurement" app (LP, one time step at a time).

Reduce the cost of buying energy by coordinating distributed generation (DG) and
batteries in response to electricity prices. Each hour is solved on its own:

    min  price[t] * P_swing              grid energy purchase
       + sum cost_g * p_gen_g            DG cost (PV = 0, diesel = 150 $/MWh)
       + mean_price * sum p_bat_b        battery energy valued at the daily mean price

P_swing is the active power leaving the swing bus, and p_bat is positive when a battery
discharges. Discharging saves the grid price but spends energy valued at the mean price,
so batteries charge when the price is below the mean and discharge when it is above.
Controls: P of PV/diesel generators and P of batteries (Q is fixed). Problem type: LP.
"""

import pandas as pd
import pyomo.environ as pyo

import distopf as opf
from distopf.api import create_case
from distopf.pyomo_models import create_lindist_model, solve

CASE_PATH = opf.CASES_DIR / "csv" / "ieee123_bat"  # gen_data has a `type` column
DIESEL_COST = 150.0  # $/MWh. PV generators cost 0.
SPIKE_HOUR, SPIKE_PRICE = 16, 200.0  # makes diesel worth running. Set to None to skip.

rows = []
battery_soc = None  # state of charge carried from one hour to the next

for hour in range(24):
    # --- Load one hour and set up the devices ---------------------------------------
    case = create_case(CASE_PATH, start_step=hour, n_steps=1)
    case.schedules["flat"] = 1.0  # constant availability profile for diesel
    if SPIKE_HOUR is not None:
        case.schedules.loc[SPIKE_HOUR, "price"] = SPIKE_PRICE
    mean_price = case.schedules["price"].mean()  # estimated daily average price
    s_base_mw = case.bus_data["s_base"].iloc[0] / 1e6

    # gen_data["type"] is "pv", "pv+bess" or "diesel". The `cost` column becomes
    # model.gen_cost. Diesel must not follow the PV profile, so give it the flat one.
    gens = case.gen_data
    is_diesel = gens["type"] == "diesel"
    gens["control_variable"] = "P"
    gens["cost"] = 0.0
    gens.loc[is_diesel, "cost"] = DIESEL_COST
    gens.loc[is_diesel, "gen_shape"] = "flat"
    diesel_devices = [f"gen_{name}" for name in gens.loc[is_diesel, "name"]]

    case.bat_data["control_variable"] = "P"
    if battery_soc is not None:
        case.bat_data["start_soc"] = case.bat_data["id"].map(battery_soc)

    # --- Build the model and add the objective ----------------------------------------
    model = create_lindist_model(case)
    t = hour  # the only time step in the model

    grid_power = sum(
        model.p_flow[fb, tb, phase, t]
        for fb, tb, phase in model.branch_phase_set
        if fb in model.swing_bus_set
    )
    grid_cost = model.price[t] * grid_power
    generation_cost = sum(
        model.gen_cost[device, phase] * model.p_gen[device, phase, t]
        for device, phase in model.gen_device_phase_set
    )
    battery_value = mean_price * sum(
        model.p_bat[device, phase, t] for device, phase in model.bat_phase_set
    )
    model.objective = pyo.Objective(
        expr=grid_cost + generation_cost + battery_value, sense=pyo.minimize
    )

    # --- Solve (LP, so HiGHS is enough) and record the hour ---------------------------
    result = solve(model, solver="appsi_highs", duals=False)
    battery_soc = result.soc.set_index("id")["value"]

    grid_mw = s_base_mw * pyo.value(grid_power)
    diesel_mw = s_base_mw * sum(
        pyo.value(model.p_gen[device, phase, t])
        for device, phase in model.gen_device_phase_set
        if device in diesel_devices
    )
    pv_mw = s_base_mw * sum(
        pyo.value(model.p_gen[device, phase, t])
        for device, phase in model.gen_device_phase_set
        if device not in diesel_devices
    )
    battery_mw = s_base_mw * sum(
        pyo.value(model.p_bat[device, phase, t]) for device, phase in model.bat_phase_set
    )
    rows.append(
        {
            "hour": hour,
            "price": pyo.value(model.price[t]),
            "grid_MW": grid_mw,
            "pv_MW": pv_mw,
            "diesel_MW": diesel_mw,
            "battery_MW": battery_mw,  # positive = discharging
            "soc_mean": battery_soc.mean(),
            "cost_$": pyo.value(model.price[t]) * grid_mw + DIESEL_COST * diesel_mw,
        }
    )

day = pd.DataFrame(rows).set_index("hour")
print(f"Estimated daily average price: {mean_price:.2f} $/MWh\n")
print(day.round(3).to_string())
print(f"\nTotal grid + diesel cost: {day['cost_$'].sum():,.2f} $")
