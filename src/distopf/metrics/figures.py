"""Figures illustrating EENS_MATH_REPORT.md.  Run: python eens_figures.py"""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter

try:
    from distopf.metrics.eens import (EENSConfig, ZoneGraph, ZoneStorage, _expected_min,
                                      eens_series, exponential_survival, island_unserved,
                                      lognormal_survival)
except ImportError:
    from eens import (EENSConfig, ZoneGraph, ZoneStorage, _expected_min, eens_series,
                      exponential_survival, island_unserved, lognormal_survival)

OUT = Path("figures"); OUT.mkdir(exist_ok=True)
R, TAU_S, H, DELTA = 4.0, 0.5, 32.0, 0.25          # dashboard defaults
KWH_PER_PU = 1000.0                                 # s_base = 1 MVA
S_exp = exponential_survival(R)
HOURS = np.arange(24)
LOAD_SHAPE = (0.6 + 0.25 * np.exp(-((HOURS - 8) / 2.5) ** 2)
              + 0.45 * np.exp(-((HOURS - 19) / 2.5) ** 2))
PV_SHAPE = np.clip(np.sin(np.pi * (HOURS - 6) / 12), 0, None)
PV_PEAK = 0.5
CLOCK = FuncFormatter(lambda x, _: f"{int(round(x)) % 24:02d}:00")

# 3-zone chain from report Section 12
_g = nx.Graph(); _g.add_nodes_from([1, 2, 3]); _g.add_edges_from([(1, 2), (2, 3)])
CHAIN = ZoneGraph({1: 1, 2: 2, 3: 3}, _g, 1, {1: 1.0, 2: 2.0, 3: 3.0})
STORAGE = ZoneStorage(e_min=np.zeros(3), e_max=np.array([0, 0, 1.0]),
                      p_max=np.array([0, 0, 0.5]), eta_charge=np.ones(3),
                      eta_discharge=np.ones(3))
P_EX, G_EX = np.array([0.1, 0.2, 0.3]), np.array([0.0, 0.0, 0.1])


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=150); plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def config(model="shed", cyclic=False, survival=S_exp):
    return EENSConfig(fault_rate=0.1, survival=survival, horizon_h=H, substep_h=DELTA,
                      switching_time_h=TAU_S, island_model=model, cyclic=cyclic)


def island_trajectory(load, gen, e0, cap, p_max, eta_c, eta_d, d, model="shed"):
    """Mirror of island_unserved that also returns battery energy (for plotting)."""
    energy = min(max(e0, 0.0), cap)
    E = np.empty(len(load) + 1); E[0] = energy
    unserved = np.zeros(len(load)); collapsed = False
    for m, (p, g) in enumerate(zip(load, gen)):
        if collapsed:
            unserved[m] = p
        else:
            net = p - g
            if net >= 0:
                dis = min(net, p_max, eta_d * energy / d)
                energy -= dis * d / eta_d
                short = net - dis
                if short > 1e-9:
                    if model == "collapse":
                        collapsed = True; unserved[m] = p
                    else:
                        unserved[m] = short
            else:
                charge = min(-net, p_max, (cap - energy) / (eta_c * d))
                energy += eta_c * charge * d
        E[m + 1] = energy
    assert np.allclose(unserved, island_unserved(load, gen, e0, cap, p_max, eta_c, eta_d,
                                                 d, model))
    return unserved, E


# ---------------------------------------------------------------- Fig 1
def fig_survival():
    h = np.linspace(0, 24, 1000); s = np.array([S_exp(x) for x in h])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    a.plot(h, s, "k", lw=2)
    a.fill_between(h, s, alpha=0.3, label=r"area $=\int_0^\infty S(h)\,dh = E[D] = 4$ h")
    a.axvline(R, ls="--", c="gray"); a.text(R + 0.2, 0.8, "mean r = 4 h", c="gray")
    a.set(xlabel="hours since fault, h", ylabel="S(h) = P(D > h)",
          title="1a. Survival function: its area is the mean repair time"); a.legend()
    b.plot(h, s, "k--", label="exponential, mean 4 h")
    for sig in (0.8, 1.2, 1.5):
        S = lognormal_survival(R, sig)
        b.plot(h, [S(x) for x in h],
               label=f"lognormal, median 4 h, σ={sig} (mean {R*math.exp(sig**2/2):.1f} h)")
    b.axhline(0.5, c="gray", lw=0.7); b.axvline(R, c="gray", lw=0.7)
    b.set(xlabel="hours since fault, h", ylabel="S(h)",
          title="1b. Lognormal curves pass S = ½ at the median; tails grow with σ")
    b.legend(fontsize=8); save(fig, "fig01_survival")


# ---------------------------------------------------------------- Fig 2
def fig_min_overshoot():
    h = np.linspace(0, 16, 1000); s = np.array([S_exp(x) for x in h])
    sw = _expected_min(S_exp, TAU_S); over = R * math.exp(-TAU_S / R)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(h, s, "k", lw=2)
    ax.fill_between(h, s, where=h <= TAU_S, color="C1", alpha=0.6,
                    label=f"∫₀^τs S = E[min(D, τs)] = {sw:.3f} h  → switching term (all zones dark)")
    ax.fill_between(h, s, where=h >= TAU_S, color="C0", alpha=0.3,
                    label=f"∫τs^∞ S = E[(D − τs)⁺] = {over:.3f} h  → island / restored-later part")
    ax.axvline(TAU_S, c="C1", ls="--"); ax.text(TAU_S + 0.15, 0.95, "τs = 0.5 h", c="C1")
    ax.set(xlabel="hours since fault", ylabel="S(h)",
           title=f"2. The two pieces add to E[D]: {sw:.3f} + {over:.3f} = {sw+over:.3f} h")
    ax.legend(fontsize=8); save(fig, "fig02_min_overshoot")


# ---------------------------------------------------------------- Fig 3
def fig_timeline():
    D = 5.0; T_empty = TAU_S + 0.5 / 0.2          # island {3}: e=0.5, net=0.2
    rows = {"Zone 1  (re-supplied, A_k)": [(0, TAU_S, "k"), (TAU_S, D - TAU_S, "tab:green")],
            "Zone 2  (FAULTED, k)": [(0, D, "k")],
            "Zone 3  (island, I_k)": [(0, TAU_S, "k"), (TAU_S, T_empty - TAU_S, "tab:orange"),
                                      (T_empty, D - T_empty, "tab:red")]}
    fig, ax = plt.subplots(figsize=(11, 3.4))
    for y, (name, segs) in enumerate(rows.items()):
        for start, width, color in segs:
            ax.broken_barh([(start, width)], (y - 0.35, 0.7), color=color)
        ax.broken_barh([(D, 7 - D)], (y - 0.35, 0.7), color="tab:green", alpha=0.35)
    for x, lab in ((TAU_S, "switching done τs"), (T_empty, "battery empty"), (D, "repair done D")):
        ax.axvline(x, c="gray", ls=":"); ax.text(x, 2.5, lab, ha="center", fontsize=8)
    ax.set_yticks(range(3), list(rows)); ax.set_ylim(-0.6, 2.8); ax.invert_yaxis()
    ax.set(xlabel="hours since fault τ (one realization, D = 5 h)",
           title="3. Fault in zone 2 of the 3-zone chain: who is dark when")
    ax.legend(handles=[Patch(color="k", label="dark"), Patch(color="tab:green", label="supplied"),
                       Patch(color="tab:orange", label="island on battery + PV"),
                       Patch(color="tab:red", label="island shedding net load (shed model)"),
                       Patch(color="tab:green", alpha=0.35, label="restored")],
              loc="lower right", fontsize=7, ncol=2)
    save(fig, "fig03_timeline")


# ---------------------------------------------------------------- Fig 4
def fig_centerpiece():
    d = 0.01; h = (np.arange(int(H / d)) + 0.5) * d; tau = TAU_S + h
    S = np.array([S_exp(x) for x in tau])
    P, G = np.full_like(h, 0.5), np.full_like(h, 0.1)           # island {2,3}
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for model, c in (("shed", "C0"), ("collapse", "C3")):
        u, _ = island_trajectory(P, G, 0.5, 1.0, 0.5, 1, 1, d, model)
        axes[0].step(tau, u, where="mid", c=c, label=f"u(τ), {model}")
        area = (u * S).sum() * d
        axes[2].fill_between(tau, u * S, step="mid", color=c, alpha=0.35,
                             label=f"u·S, {model}: area = E[ENS_island] = {area:.4f} p.u.·h")
    axes[1].plot(tau, S, "k", label="S(τ) = P(outage still on)")
    for ax in axes:
        ax.axvspan(0, TAU_S, color="gray", alpha=0.2)
    axes[0].text(0.02, 0.25, "switching\n(counted in\nswitching term)", fontsize=7)
    axes[0].axvline(TAU_S + 1.25, c="gray", ls=":")
    axes[0].text(TAU_S + 1.3, 0.45, "battery empty (T = e/n = 1.25 h)", fontsize=8)
    axes[0].set(ylabel="p.u.", title="4a. Unserved power if the outage lasted forever (simulated ONCE)")
    axes[1].set(ylabel="S", title="4b. Weight: probability the outage is still on")
    axes[2].set(ylabel="p.u.", xlabel="hours since fault τ",
                title="4c. Product: expected unserved power; its area is expected energy")
    for ax in axes: ax.legend(fontsize=8)
    axes[2].set_xlim(0, 20); save(fig, "fig04_centerpiece_uS")


# ---------------------------------------------------------------- Fig 5
def fig_island_day():
    d = DELTA; h = (np.arange(int(round(H / d))) + 0.5) * d; tau = TAU_S + h
    w = np.array([S_exp(x) for x in tau])
    fig, axes = plt.subplots(3, 2, figsize=(13, 8.5), sharex="col", sharey="row")
    for col, start in enumerate((10, 18)):
        rows = (start + np.floor(tau + 1e-9).astype(int)) % 24
        P, G = 0.5 * LOAD_SHAPE[rows], PV_PEAK * PV_SHAPE[rows]
        u, E = island_trajectory(P, G, 0.5, 1.0, 0.5, 1, 1, d)
        clock = start + tau
        a0, a1, a2 = axes[:, col]
        a0.step(clock, P, where="mid", label="island load (zones 2+3)")
        a0.step(clock, G, where="mid", c="gold", label="available PV")
        a0.set_title(f"Fault at {start:02d}:00, battery 50 % full")
        a1.plot(start + TAU_S + np.arange(len(E)) * d, E, c="C2")
        a1.axhline(1.0, ls=":", c="gray")
        a2.step(clock, u, where="mid", c="C3", label="u (if still out)")
        a2.fill_between(clock, u * w, step="mid", color="C3", alpha=0.3, label="u·S")
        a2.set_title(f"E_isl = {(u*w).sum()*d:.3f} p.u.·h", fontsize=10)
        for ax in (a0, a1, a2): ax.xaxis.set_major_formatter(CLOCK)
        a0.legend(fontsize=8); a2.legend(fontsize=8); a2.set_xlabel("clock time")
    axes[0, 0].set_ylabel("p.u."); axes[1, 0].set_ylabel("battery energy e (p.u.·h)")
    axes[2, 0].set_ylabel("p.u.")
    fig.suptitle("5. Same island, different start time: daytime PV recharges the battery; "
                 "an evening fault drains it", y=1.0)
    save(fig, "fig05_island_dispatch_day")


# ---------------------------------------------------------------- Fig 6
def fig_eens_over_day():
    load = np.outer(LOAD_SHAPE, P_EX); gen = np.zeros((24, 3)); gen[:, 2] = PV_PEAK * PV_SHAPE
    cfg = config(cyclic=True)
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    a0.plot(HOURS, load.sum(1), label="total load"); a0.plot(HOURS, gen[:, 2], c="gold", label="PV (zone 3)")
    a0.set(ylabel="p.u.", title="6a. Daily profiles"); a0.legend()
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        energy = np.zeros((24, 3)); energy[:, 2] = frac
        res = eens_series(CHAIN, load, gen, STORAGE, energy, 1.0, cfg)
        a1.plot(HOURS, res["annualized"] * KWH_PER_PU, marker="o", ms=3, label=f"battery {frac:.0%}")
    res0 = eens_series(CHAIN, load, gen, ZoneStorage.empty(3), np.zeros((24, 3)), 1.0, cfg)
    a1.plot(HOURS, res0["annualized"] * KWH_PER_PU, "k--", label="no battery")
    a1.set(xlabel="step (hour of day)", ylabel="annualized EENS (kWh/yr)",
           title="6b. State-dependent EENS(t): depends on stored energy AND the hours ahead")
    a1.legend(fontsize=8, ncol=3); save(fig, "fig06_eens_over_day")


# ---------------------------------------------------------------- Fig 7
def worked_terms(model="shed"):
    h = (np.arange(int(round(H / DELTA))) + 0.5) * DELTA
    wf = np.array([S_exp(x) for x in h]); wi = np.array([S_exp(TAU_S + x) for x in h])
    sw = _expected_min(S_exp, TAU_S); out = []
    for k in CHAIN.zones:
        _, islands = CHAIN.split(k)
        f = P_EX[k - 1] * wf.sum() * DELTA
        s = sw * (P_EX.sum() - P_EX[k - 1]); isl = 0.0
        for I in islands:
            idx = [z - 1 for z in I]; n = len(h)
            u = island_unserved(np.full(n, P_EX[idx].sum()), np.full(n, G_EX[idx].sum()),
                                0.5, 1.0, 0.5, 1.0, 1.0, DELTA, model)
            isl += (u * wi).sum() * DELTA
        out.append((f, s, isl))
    return np.array(out)


def fig_breakdown():
    T = worked_terms(); ens = T.sum(1); rates = np.array([0.1, 0.2, 0.3])
    res = eens_series(CHAIN, P_EX[None], G_EX[None], STORAGE, np.array([[0, 0, 0.5]]), 1.0, config())
    print("check vs eens_series:", ens.round(5), res.filter(like="ens_fault").values.round(5),
          "conditional", round(res['conditional'][0], 5), "(report: 1.40314)")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [3, 2]})
    bottom = np.zeros(3)
    for j, (lab, c) in enumerate((("faulted zone", "C3"), ("switching", "C1"), ("island", "C0"))):
        a.bar(["fault in zone 1", "fault in zone 2", "fault in zone 3"], T[:, j], bottom=bottom,
              color=c, label=lab); bottom += T[:, j]
    for i, v in enumerate(ens):
        a.text(i, v + 0.03, f"{v:.4f}\nweight Λk/Λ = {rates[i]/rates.sum():.3f}", ha="center", fontsize=8)
    a.set(ylabel="ENS_k (p.u.·h)", ylim=(0, 2.1), title="7a. Worked example (§12): ENS per fault zone")
    a.legend()
    contrib = rates / rates.sum() * ens; bottom = 0
    for i, c in enumerate(contrib):
        b.bar(["conditional\n(p.u.·h / fault)"], [c], bottom=bottom, color=f"C{i+4}", label=f"zone {i+1}")
        bottom += c
    b.bar(["annualized\n(p.u.·h / yr)"], [rates @ ens], color="gray")
    b.text(1, rates @ ens + 0.02, f"= Λ × conditional\n= 0.6 × {contrib.sum():.4f}", ha="center", fontsize=8)
    b.set(title="7b. Combining fault locations"); b.legend(fontsize=8)
    save(fig, "fig07_worked_example_breakdown")


# ---------------------------------------------------------------- Fig 8
def fig_monotonic():
    es = np.linspace(0, 1, 21); fig, ax = plt.subplots(figsize=(8, 4.5))
    for model in ("shed", "collapse"):
        vals = [eens_series(CHAIN, P_EX[None], G_EX[None], STORAGE, np.array([[0, 0, e]]), 1.0,
                            config(model))["annualized"][0] for e in es]
        ax.plot(es, vals, marker="o", ms=3, label=model)
    nb = eens_series(CHAIN, P_EX[None], G_EX[None], ZoneStorage.empty(3), np.zeros((1, 3)), 1.0,
                     config())["annualized"][0]
    ax.axhline(nb, c="k", ls="--", label=f"no battery = {nb:.4f}")
    ax.annotate("empty battery still forms the island\n(PV serves load) → gap vs no battery",
                xy=(0, 0.945), xytext=(0.25, 1.0), arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax.set(xlabel="usable stored energy in zone 3 (p.u.·h)", ylabel="annualized (p.u.·h / yr)",
           title="8. Monotonicity (§8.4): more storage never increases EENS")
    ax.legend(); save(fig, "fig08_monotonicity")


# ---------------------------------------------------------------- Fig 9
def lognormal_tail(median, sigma, horizon):
    mu = math.log(median); mean = math.exp(mu + sigma**2 / 2)
    Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    S_H = 1 - Phi((math.log(horizon) - mu) / sigma)
    return mean * Phi((mu + sigma**2 - math.log(horizon)) / sigma) - horizon * S_H, mean


def fig_truncation():
    h = np.linspace(0.01, 100, 2000)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3))
    for sig, c in ((0.8, "C0"), (1.2, "C1"), (1.5, "C3")):
        S = np.array([lognormal_survival(R, sig)(x) for x in h])
        a.plot(h, S, c=c, label=f"σ = {sig}")
        a.fill_between(h, S, where=h >= H, color=c, alpha=0.3)
    a.axvline(H, c="k", ls="--"); a.text(H + 1, 0.6, "H = 32 h\nshaded area is dropped")
    a.set(xlabel="h", ylabel="S(h)", title="9a. Lognormal tails beyond the horizon")
    a.legend()
    sigmas = np.array([0.5, 0.8, 1.0, 1.2, 1.5])
    share = [100 * lognormal_tail(R, s, H)[0] / lognormal_tail(R, s, H)[1] for s in sigmas]
    need = R * np.exp(sigmas * 3.0902)          # S(H*) = 1e-3
    bars = b.bar([str(s) for s in sigmas], share, color="C3")
    for bar, n in zip(bars, need):
        b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
               f"H for S<1e-3:\n{n:.0f} h", ha="center", fontsize=7)
    b.set(xlabel="σ", ylabel="% of E[D] lost", title="9b. Underestimate at H = 32 h (median 4 h)")
    save(fig, "fig09_lognormal_truncation")


# ---------------------------------------------------------------- Fig 10
def fig_numerics():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.3))
    h = np.linspace(0, 12, 500); a.plot(h, [S_exp(x) for x in h], "k", lw=2, label="S(h)")
    d = 1.0                                       # exaggerated for visibility (code: 0.25 h)
    for m in range(12):
        mid = (m + 0.5) * d
        a.add_patch(Rectangle((m * d, 0), d, S_exp(mid), fc="C0", alpha=0.3, ec="C0"))
        a.plot(mid, S_exp(mid), "o", c="C0", ms=4)
    a.set(xlabel="h", title="10a. Midpoint rule: height = S at substep midpoint (δ exaggerated to 1 h)")
    a.legend()
    start, tau = 20, (np.arange(int(H / DELTA)) + 0.5) * DELTA
    rows = (start + np.floor(tau + 1e-9).astype(int)) % 24
    b.step(np.arange(24) + 0.5, LOAD_SHAPE, where="mid", c="gray", label="hourly profile (one day)")
    b.plot(start + tau, LOAD_SHAPE[rows], ".", c="C1", ms=4, label="look-ahead samples from step 20")
    b.axvspan(24, start + H, color="C1", alpha=0.1)
    b.text(26, LOAD_SHAPE.max() * 0.98, "cyclic=True: wraps to\nthe start of the same day", fontsize=8)
    b.set(xlabel="hours (unwrapped)", ylabel="load shape",
          title="10b. _lookahead: row = t + floor(h/Δt), mod N")
    b.legend(fontsize=8, loc="lower left"); save(fig, "fig10_numerics")


# ---------------------------------------------------------------- Fig 11
def fig_zone_graphs():
    ieee = nx.Graph([(1, 2), (2, 3), (2, 7), (3, 4), (3, 6), (4, 5), (5, 7)])
    ieee_len = {1: 0, 2: 3.277, 3: 1.509, 4: 3.505, 5: 1.890, 6: 0, 7: 1.699}
    pos_ieee = {1: (0, 0), 2: (1, 0), 3: (2, 0.6), 7: (2, -0.6), 4: (3, 0.6), 5: (3, -0.6), 6: (2, 1.5)}
    cases = [("3-zone chain, fault in 2", CHAIN.graph, {1: (0, 0), 2: (1, 0), 3: (2, 0)},
              {1: 1, 2: 2, 3: 3}, 2),
             ("ieee123, fault in 2", ieee, pos_ieee, ieee_len, 2),
             ("ieee123, fault in 3", ieee, pos_ieee, ieee_len, 3),
             ("ieee123, fault in 5 (loop → no island)", ieee, pos_ieee, ieee_len, 5)]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, (title, g, pos, lens, k) in zip(axes, cases):
        rest = g.subgraph(set(g) - {k}); color = {k: "tab:red"}
        for comp in nx.connected_components(rest):
            for z in comp:
                color[z] = "tab:green" if 1 in comp else "tab:orange"
        nx.draw_networkx_edges(g, pos, ax=ax, edgelist=[e for e in g.edges if k not in e])
        nx.draw_networkx_edges(g, pos, ax=ax, edgelist=[e for e in g.edges if k in e],
                               style="dashed", edge_color="tab:red")
        nx.draw_networkx_nodes(g, pos, ax=ax, node_color=[color[n] for n in g], node_size=700)
        nx.draw_networkx_labels(g, pos, ax=ax, labels={n: f"{n}\n{lens[n]:g} km" for n in g},
                                font_size=7)
        ax.set_title(title, fontsize=10); ax.axis("off")
    fig.legend(handles=[Patch(color="tab:red", label="faulted (switches opened: dashed)"),
                        Patch(color="tab:green", label="re-supplied from source zone 1"),
                        Patch(color="tab:orange", label="island")], loc="lower center", ncol=3)
    fig.suptitle("11. ZoneGraph.split: remove faulted zone, classify remaining components")
    save(fig, "fig11_zone_graphs")


if __name__ == "__main__":
    for f in (fig_survival, fig_min_overshoot, fig_timeline, fig_centerpiece, fig_island_day,
              fig_eens_over_day, fig_breakdown, fig_monotonic, fig_truncation, fig_numerics,
              fig_zone_graphs):
        f()