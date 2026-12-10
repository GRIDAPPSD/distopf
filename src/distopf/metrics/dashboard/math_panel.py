"""Content of the "Math" tab: the EENS calculation at the selected time step,
from the inputs to each KPI, with every intermediate value.

Pure functions from state.MathDetail (and the Scenario) to Dash components.
"""

from __future__ import annotations

from dash import html

from distopf.metrics.dashboard.figures import format_kwh
from distopf.metrics.dashboard.state import MathDetail, Scenario


def _table(
    header: list[str],
    rows: list[list[str]],
    total: list[str] | None = None,
    wide_last: bool = False,
    footer: list[list[str]] = (),
) -> html.Table:
    """Table with right-aligned numbers; an optional bold total row, then
    optional plain footer rows."""
    body = [html.Tr([html.Td(cell) for cell in row]) for row in rows]
    if total is not None:
        body.append(html.Tr([html.Td(cell) for cell in total], className="total"))
    body += [html.Tr([html.Td(cell) for cell in row]) for row in footer]
    return html.Table(
        [
            html.Thead(html.Tr([html.Th(name) for name in header])),
            html.Tbody(body),
        ],
        className="math-table wide-last" if wide_last else "math-table",
    )


def _section(title: str, *children) -> html.Section:
    return html.Section([html.H3(title, className="math-title"), *children])


def _equation(text: str) -> html.Code:
    return html.Code(text, className="math-equation")


def _note(text: str) -> html.P:
    return html.P(text, className="math-note")


def _fault_rates(detail: MathDetail) -> html.Section:
    zones = detail.zones
    rows = [
        [
            str(zone),
            format_kwh(row.length_km),
            format_kwh(row.rate_per_km),
            format_kwh(row.faults_per_year),
            f"{100 * row.share:.1f} %",
            format_kwh(row.step_probability),
        ]
        for zone, row in zones.iterrows()
    ]
    total = [
        "Total",
        format_kwh(detail.total_length_km),
        "",
        format_kwh(detail.total_faults_per_year),
        "100 %",
        "",
    ]
    return _section(
        "1. How often each zone faults",
        _equation(
            "λₖ = (faults/km/yr)ₖ · lengthₖ        Λ = Σₖ λₖ        "
            "share = λₖ / Λ        Pₖ = 1 − e^(−λₖ·Δt/8760)"
        ),
        _note(
            f"Δt = {format_kwh(detail.delta_t_h)} h per step. Pₖ is the chance of a "
            "fault in zone k during this step; share is where a fault lands, "
            "given that one happens."
        ),
        _table(
            ["Zone", "km", "faults/km/yr", "λₖ (faults/yr)", "share", "Pₖ"],
            rows,
            total,
        ),
    )


def _energy_not_served(detail: MathDetail, scenario: Scenario) -> html.Section:
    zones = detail.zones
    rows = [
        [
            str(zone),
            format_kwh(row.outage_kwh),
            format_kwh(row.switching_kwh),
            format_kwh(row.island_kwh),
            format_kwh(row.ens_kwh),
            row.scope,
        ]
        for zone, row in zones.iterrows()
    ]
    repair = (
        f"{scenario.repair_distribution} repair time, "
        f"{'median' if scenario.repair_distribution == 'lognormal' else 'mean'} "
        f"{format_kwh(scenario.repair_time_h)} h"
    )
    return _section(
        "2. Energy not served if zone k faults (kWh)",
        _equation("ENSₖ = outage + switching + island"),
        html.Ul(
            [
                html.Li(
                    "outage: zone k's own load for as long as the repair lasts "
                    f"({repair})."
                ),
                html.Li(
                    "switching: every other zone's load for the expected time "
                    f"to isolate the fault, E[min(D, τs)] = "
                    f"{format_kwh(detail.switching_h)} h (τs = "
                    f"{format_kwh(scenario.switching_time_h)} h)."
                ),
                html.Li(
                    "island: load that zones cut off from the source cannot "
                    "serve from their batteries and generation "
                    f"({scenario.island_model} model)."
                ),
            ],
            className="math-list",
        ),
        _table(
            ["Fault zone", "outage", "switching", "island", "ENSₖ", "Other zones"],
            rows,
            wide_last=True,
        ),
    )


def _combine(detail: MathDetail, day_risk_kwh: float) -> html.Section:
    zones = detail.zones
    rows = [
        [
            str(zone),
            format_kwh(row.ens_kwh),
            format_kwh(row.conditional_kwh),
            format_kwh(row.annualized_kwh),
            format_kwh(row.step_risk_kwh),
        ]
        for zone, row in zones.iterrows()
    ]
    conditional = zones["conditional_kwh"].sum()
    annualized = zones["annualized_kwh"].sum()
    step_risk = zones["step_risk_kwh"].sum()
    total = [
        "Sum",
        "",
        format_kwh(conditional),
        format_kwh(annualized),
        format_kwh(step_risk),
    ]
    return _section(
        "3. Combining the zones into the KPIs",
        _table(
            [
                "Zone",
                "ENSₖ (kWh)",
                "(λₖ/Λ)·ENSₖ (kWh)",
                "λₖ·ENSₖ (kWh/yr)",
                "Pₖ·ENSₖ (kWh)",
            ],
            rows,
            total,
        ),
        html.Ul(
            [
                html.Li(
                    f"EENS per fault = Σₖ (λₖ/Λ)·ENSₖ = {format_kwh(conditional)} kWh"
                ),
                html.Li(
                    f"Annualized EENS = Σₖ λₖ·ENSₖ = {format_kwh(annualized)} kWh/yr"
                ),
                html.Li(f"Step risk = Σₖ Pₖ·ENSₖ = {format_kwh(step_risk)} kWh"),
                html.Li(
                    "Total day risk = Σₜ step risk(t) over all time steps = "
                    f"{format_kwh(day_risk_kwh)} kWh"
                ),
                html.Li(
                    f"Check: Λ · EENS per fault = {format_kwh(detail.total_faults_per_year)}"
                    f" · {format_kwh(conditional)} = {format_kwh(annualized)} kWh/yr, and "
                    f"annualized · Δt / 8760 ≈ {format_kwh(annualized * detail.delta_t_h / 8760)}"
                    " kWh ≈ step risk."
                ),
            ],
            className="math-list",
        ),
    )


def _loss_matrix(detail: MathDetail) -> html.Section:
    """Where the energy is lost: faults in rows, customers in columns."""
    zone_ids = list(detail.loss.columns)
    rows = [
        [f"fault in {fault_zone}"]
        + [format_kwh(detail.loss.loc[fault_zone, zone]) for zone in zone_ids]
        + [format_kwh(detail.loss.loc[fault_zone].sum())]
        for fault_zone in detail.loss.index
    ]
    eens = detail.eens_at_zone
    total = (
        ["EENSⱼ (kWh)"]
        + [format_kwh(eens[zone]) for zone in zone_ids]
        + [format_kwh(eens.sum())]
    )
    percent = [
        100 * eens[zone] / detail.load_kwh[zone] if detail.load_kwh[zone] > 0 else 0.0
        for zone in zone_ids
    ]
    footer = [
        ["zone load this step"]
        + [format_kwh(detail.load_kwh[zone]) for zone in zone_ids]
        + [format_kwh(detail.load_kwh.sum())],
        ["EENSⱼ as % of load"]
        + [format_kwh(value) for value in percent]
        + [format_kwh(100 * eens.sum() / detail.load_kwh.sum())],
    ]
    return _section(
        "4. Where the energy is lost (EENS of each zone)",
        _equation("EENSⱼ = Σₖ Pₖ · lossₖⱼ        system EENS = Σⱼ EENSⱼ = step risk"),
        _note(
            "lossₖⱼ is the energy (kWh) lost at zone j's customers when zone k "
            "faults. Rows sum to ENSₖ from section 2. An island's shortfall is "
            "shared among its zones in proportion to their load. The EENSⱼ row "
            "weights each fault row by Pₖ and is what the network shows by default."
        ),
        _table(
            ["Loss at zone →"] + [str(zone) for zone in zone_ids] + ["Row sum"],
            rows,
            total,
            footer=footer,
        ),
    )


def _sensitivities() -> html.Section:
    return _section(
        "5. How the inputs move the results",
        html.Ul(
            [
                html.Li(
                    "Scale every fault rate by c: Λ, annualized EENS and step "
                    "risk scale by c. EENS per fault does not change, because "
                    "only the relative rates set the shares."
                ),
                html.Li(
                    "Raise one zone's rate or length: its share grows, pulling "
                    "EENS per fault toward that zone's ENSₖ, and the totals "
                    "grow by λₖ·ENSₖ."
                ),
                html.Li(
                    "Longer repair time: the outage term of every ENSₖ grows, "
                    "and so does the island term once batteries run out."
                ),
                html.Li(
                    "Longer switching time: the switching term grows for every "
                    "other zone, and islands start their battery run later."
                ),
                html.Li(
                    "More battery SOC: only the island term falls, and only "
                    "for faults that leave an island with a battery."
                ),
                html.Li(
                    "Time step: the load and PV profiles change ENSₖ hour by "
                    "hour, which is what the plot over the day shows."
                ),
            ],
            className="math-list",
        ),
    )


def math_panel(detail: MathDetail, scenario: Scenario, day_risk_kwh: float) -> html.Div:
    """The Math tab for one time step; day_risk_kwh is the sum of step risks."""
    return html.Div(
        [
            html.P(
                f"Time step {detail.time_step}. All energies in kWh.",
                className="math-note",
            ),
            _fault_rates(detail),
            _energy_not_served(detail, scenario),
            _combine(detail, day_risk_kwh),
            _loss_matrix(detail),
            _sensitivities(),
        ],
        className="math-panel",
    )
