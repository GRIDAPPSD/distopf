# Expected Energy Not Served (EENS) at Every Simulation Step: Mathematical Report

**Date:** 2026-12-07
**Source analyzed:** [`eens.py`](eens.py) (core) and [`dashboard/state.py`](dashboard/state.py) (dashboard data layer)
**Purpose:** Explain, from first principles, what the EENS metric in `distopf.metrics` computes, why each formula is right, and which simplifying choices the code makes. Every formula below matches the code unless it is labeled *background* or *approximation*.

## Summary

For each time step $t$ of a DistOPF run, the code answers one question: *if a line fault happened right now, how much energy would customers expect to lose before the fault is repaired?* The answer depends on the operating state at $t$: how full the batteries are, and what load and PV the next hours bring. A full battery or a sunny afternoon can keep a cut-off part of the feeder running as an island, so EENS goes down.

The method has four parts:

1. **Zones.** Switches split the feeder into zones. A fault takes out its whole zone until repair. Every other zone is dark briefly while switches are operated. After that, zones that can still reach the substation are re-supplied, and every other group of zones becomes an island running on its own batteries and PV.
2. **Fault locations.** Each zone faults at a known rate (faults per km per year times its line length). Weighting by these rates gives the probability that a fault, if one happens, is in a particular zone.
3. **Random repair time.** The repair time $D$ is random. Its distribution enters only through the *survival function* $S(h)=P(D>h)$, using the identity $\mathbb{E}[\text{ENS}] = \int u(\tau)\,S(\tau)\,d\tau$. Here $u(\tau)$ is the unserved power *if the outage were still on* at time $\tau$. The trajectory $u$ is simulated once, and $S$ supplies the weights.
4. **Three outputs per step.** These are the expected kWh *per fault*, the expected kWh *from faults in this step*, and an *annualized* kWh/yr rate. Averaged over a year of steps, the annualized rate recovers the classical annual EENS.

Section 2 is a self-contained primer on the probability used here. Readers who know survival functions can skip to Section 3.

---

## 1. Notation

| Symbol | Meaning | Code |
|---|---|---|
| $t$ | Simulation step position, $t = 0,\dots,N-1$ | `step` |
| $N$ | Number of simulation steps | `load.shape[0]` |
| $\Delta t$ | Simulation step length (h) | `delta_t` (`model.delta_t`) |
| $k$ | Faulted zone | `faulted` |
| $j$ | Any zone | |
| $\mathcal{Z}$ | Set of zones | `ZoneGraph.zones` |
| $z_0$ | Source (substation) zone, the zone containing the swing bus | `ZoneGraph.source_zone` |
| $G=(\mathcal Z, \mathcal E)$ | Zone graph: one edge per switch linking two zones | `ZoneGraph.graph` |
| $\mathcal{A}_k$ | Zones re-supplied after a fault in $k$ (component of $G\setminus k$ containing $z_0$) | first output of `ZoneGraph.split` |
| $\mathcal{I}_k$ | Islands after a fault in $k$ (other components of $G\setminus k$) | second output of `split` |
| $\ell_k$ | Total line length in zone $k$ (km, or the `length` unit) | `ZoneGraph.length` |
| $\lambda_k$ | Fault rate per unit length per year in zone $k$ | `EENSConfig.zone_fault_rate` |
| $\Lambda_k=\lambda_k\ell_k$ | Fault rate of zone $k$ (faults/yr) | `rates` |
| $\Lambda=\sum_k\Lambda_k$ | Total fault rate | `rates.sum()` |
| $D$ | Repair time (h), a random variable | |
| $S(h)=P(D>h)$ | Survival function of $D$ | `EENSConfig.survival` |
| $r$ | Mean (exponential) or median (lognormal) repair time | `mean_h`, `median_h`, `Scenario.repair_time_h` |
| $\sigma$ | Lognormal log-standard deviation | `sigma`, `repair_sigma` |
| $\tau_s$ | Switching (isolation and reconfiguration) time (h) | `switching_time_h` |
| $H$ | Look-ahead horizon (h) | `horizon_h` |
| $\delta$ | Substep (h) | `substep_h` |
| $M=\operatorname{round}(H/\delta)$ | Number of substeps | `len(midpoints)` |
| $h_m=(m+\tfrac12)\delta$ | Substep midpoints, $m=0,\dots,M-1$ | `midpoints` |
| $P_j[t]$ | Scheduled active load of zone $j$ in step $t$ (p.u.) | `load[t, j]` |
| $G_j[t]$ | Available active generation of zone $j$ in step $t$ (p.u.) | `generation[t, j]` |
| $E_j(t)$ | Battery energy in zone $j$ at the *start* of step $t$ (p.u.·h) | `stored_energy[t, j]` |
| $E^{\min}_j, E^{\max}_j$ | Battery energy floor and ceiling in zone $j$ (p.u.·h) | `ZoneStorage.e_min`, `e_max` |
| $P^{\text{bat}}_j$ | Battery power limit in zone $j$ (p.u.) | `ZoneStorage.p_max` |
| $\eta_c,\eta_d$ | Charge and discharge efficiencies | `eta_charge`, `eta_discharge` |
| $u(\tau)$ | Unserved power at time $\tau$ after the fault, if the outage is still on | |
| $\text{ENS}_k(t)$ | Expected unserved energy for a fault in zone $k$ at the start of step $t$ (p.u.·h) | `ens_fault_zone_<k>` |

Powers are per unit on the case `s_base` and energies are p.u.·h. One p.u.·h equals $s_\text{base}/10^3$ kWh when `s_base` is in VA.

---

## 2. Probability primer

This section builds up the five facts the method uses. Each one has a short proof.

### 2.1 Rate versus probability; the Poisson process

A **rate** counts events per unit time, e.g. 0.3 faults per year. It is not a probability. A rate can exceed 1, and it has units. A **probability** is a unitless number between 0 and 1 attached to an event, such as "at least one fault during the next hour".

The standard model for faults that strike "at random, at a constant average rate" is the **Poisson process** [13, 14]. It rests on two assumptions:

- **Small intervals.** In a short interval of length $dt$, the probability of one event is $\Lambda\,dt$, and the probability of two or more is negligible (order $dt^2$).
- **Independence.** What happens in disjoint intervals is independent.

**Probability of no fault in $\Delta t$.** Split $\Delta t$ into $n$ short pieces. Each piece is fault-free with probability $1-\Lambda\Delta t/n$, and the pieces are independent, so

$$
P(\text{no fault in }\Delta t)=\lim_{n\to\infty}\left(1-\frac{\Lambda\Delta t}{n}\right)^n=e^{-\Lambda\Delta t},
\qquad
P(\text{at least one fault})=1-e^{-\Lambda\Delta t}\approx \Lambda\Delta t .
$$

The approximation $1-e^{-x}\approx x$ holds for small $x$. The *expected number* of faults in $\Delta t$ is exactly $\Lambda\Delta t$. For feeders, $\Lambda\Delta t$ is around $10^{-4}$ for one hour, so these numbers are practically equal.

**Units.** $\Lambda$ is per year and $\Delta t$ is in hours, so the code uses $\Lambda_k\Delta t/8760$ (`HOURS_PER_YEAR`).

### 2.2 Which zone faulted, given that a fault occurred

Each zone faults as an independent Poisson process with rate $\Lambda_k$. The first fault in zone $k$ arrives after an exponential waiting time $T_k$ with $P(T_k>s)=e^{-\Lambda_k s}$ (that is the "no fault in $s$" probability above). The probability that zone $k$ faults first is

$$
P\Big(T_k<\min_{j\ne k}T_j\Big)=\int_0^\infty \underbrace{\Lambda_k e^{-\Lambda_k s}}_{\text{density of }T_k}\;\underbrace{e^{-(\Lambda-\Lambda_k)s}}_{\text{others later}}\,ds=\frac{\Lambda_k}{\Lambda}.
$$

So, **given** that a fault happens, it is in zone $k$ with probability $\Lambda_k/\Lambda$. This is a **conditional probability**: the probability of one event once we know another has happened, $P(A\mid B)=P(A\cap B)/P(B)$.

### 2.3 Expectation, indicators and linearity

The **expectation** $\mathbb{E}[X]$ is the probability-weighted average of a random quantity $X$. Two tools do most of the work in this report:

- **Indicator.** $\mathbf 1\{A\}$ is 1 if event $A$ happens and 0 otherwise. Its expectation is the probability of the event: $\mathbb{E}[\mathbf 1\{A\}]=1\cdot P(A)+0\cdot(1-P(A))=P(A)$.
- **Linearity.** $\mathbb{E}[aX+bY]=a\,\mathbb{E}[X]+b\,\mathbb{E}[Y]$ for any random variables, independent or not. The same holds for sums and integrals of random quantities: the expectation of an integral is the integral of the expectations. For nonnegative integrands this is Tonelli's theorem.

### 2.4 Survival function and $\mathbb{E}[X]=\int_0^\infty S(x)\,dx$

For a nonnegative random variable $X$ (such as a repair time), the **survival function** is $S(x)=P(X>x)$: the probability that $X$ is still "alive" (not finished) at $x$. It starts at $S(0)=1$ when $P(X=0)=0$, decreases, and tends to 0.

**Claim.** $\mathbb{E}[X]=\int_0^\infty S(x)\,dx$.

**Proof.** Any nonnegative number can be written as an integral of an indicator: $X=\int_0^X 1\,dx=\int_0^\infty \mathbf 1\{X>x\}\,dx$. Take expectations and use linearity (Section 2.3):

$$
\mathbb{E}[X]=\int_0^\infty \mathbb{E}\big[\mathbf 1\{X>x\}\big]\,dx=\int_0^\infty P(X>x)\,dx=\int_0^\infty S(x)\,dx. \qquad\blacksquare
$$

**Intuition.** Picture a crowd of outages that all start at time 0. At time $x$, a fraction $S(x)$ of them is still on. Adding up "fraction still on" over time gives the average duration.

### 2.5 Expected value of a minimum, and of the overshoot

**Minimum.** Let $\tau\ge 0$ be fixed. Then $\min(D,\tau)=\int_0^\tau \mathbf 1\{D>x\}\,dx$: the integrand is 1 until $D$ or $\tau$, whichever comes first. Taking expectations gives

$$
\mathbb{E}[\min(D,\tau)]=\int_0^\tau S(x)\,dx .
$$

**Overshoot.** Similarly, $(D-\tau)^+=\max(D-\tau,0)=\int_\tau^\infty\mathbf 1\{D>x\}\,dx$, so $\mathbb{E}[(D-\tau)^+]=\int_\tau^\infty S(x)\,dx$. Adding the two:

$$
\mathbb{E}[\min(D,\tau)]+\mathbb{E}[(D-\tau)^+]=\mathbb{E}[D].
$$

This identity explains why a dark island loses its load for exactly the full repair time on average (Section 7.4).

### 2.6 The exponential distribution and "memorylessness"

An exponential repair time with mean $r$ has

$$
S(h)=e^{-h/r},\qquad \mathbb{E}[D]=\int_0^\infty e^{-h/r}dh=r,\qquad \mathbb{E}[\min(D,\tau)]=r\,(1-e^{-\tau/r}).
$$

**Memoryless.** $S(a+b)=e^{-(a+b)/r}=S(a)\,S(b)$, which gives

$$
P(D>a+b\mid D>a)=\frac{S(a+b)}{S(a)}=S(b).
$$

In words: a crew that has already worked $a$ hours is no closer to finishing than a crew that just started. That is unrealistic for repairs, but it makes closed forms easy (Section 8.3).

Code: `exponential_survival(mean_h)` returns `exp(-max(h, 0) / mean_h)`.

### 2.7 The lognormal distribution

$D$ is **lognormal** with median $r$ and log-standard deviation $\sigma$ if $\ln D\sim\mathcal N(\ln r,\sigma^2)$. This shape suits repair times: always positive, most repairs moderate, a long right tail of hard ones. Even IEEE Std 1366 treats daily reliability data as lognormal in its "2.5 beta" major-event-day method [3].

The survival function follows from the normal distribution. Let $Z$ be a standard normal and $\Phi$ its cumulative distribution function. Then

$$
S(h)=P(\ln D>\ln h)=P\!\left(Z>\frac{\ln h-\ln r}{\sigma}\right)=1-\Phi\!\left(\frac{\ln h-\ln r}{\sigma}\right)=\tfrac12\operatorname{erfc}\!\left(\frac{\ln h-\ln r}{\sigma\sqrt2}\right),
$$

using $1-\Phi(x)=\tfrac12\operatorname{erfc}(x/\sqrt2)$. The code uses exactly this formula, `0.5 * math.erfc(z)` with `z = (log h - log median) / (sigma * sqrt 2)`, and returns $S(h)=1$ for $h\le0$ (`lognormal_survival`).

Note that $r$ is the **median** here: $S(r)=\tfrac12$. The **mean** is larger, $\mathbb{E}[D]=r\,e^{\sigma^2/2}$. For example, $r=4$ h and $\sigma=0.8$ give a mean of 5.51 h. The lognormal is not memoryless: its chance of finishing in the next hour first rises and then falls with elapsed time.

---

## 3. Problem statement and the classical idea

### 3.1 Classical EENS

Classical distribution reliability uses failure-modes-and-effects analysis [1, 2]. For every component (here, every zone) $k$ and every load point $j$, it asks how long $j$ is out when $k$ fails. The answer, $r_{kj}$, is either the repair time of $k$ or a shorter switching time if $j$ can be isolated and re-supplied. The classical index is then

$$
\text{EENS}_\text{classical}=\sum_k \lambda_k\ell_k\sum_j P_j\,r_{kj}\quad\text{[energy/yr]},
$$

the "$\sum\lambda\, r\, L$" formula, with $P_j$ the average load at $j$. The related customer indices [3] are:

- **SAIFI**: average number of sustained interruptions per customer per year.
- **SAIDI**: average total interruption duration per customer per year.
- **CAIDI** $=$ SAIDI/SAIFI.

EENS weights the same outage durations by load instead of by customer count.

### 3.2 What is new here

The classical index is one number per year, built from *average* loads, and treats storage and PV only statistically. This code computes a **state-dependent** $\text{EENS}(t)$ at every simulation step instead. It is built from:

- the battery energy at the start of step $t$,
- the load and available-PV profiles over the following hours,
- the island energy balance those imply.

The literature on islanded operation with DG and storage [4–9] and outage-survivability analysis for PV+storage [10] work in the same direction. The per-step evaluation inside an OPF time series is the specific contribution here. It turns reliability into something an operator or an optimizer can see change from hour to hour.

---

## 4. Zones and restoration after a fault

### 4.1 Building the zone graph (`build_zone_graph`)

1. **Bus graph.** Make a graph of buses with an edge for every branch whose `type` is **not** `"switch"` (lines, transformers, regulators and so on).
2. **Zones.** Each connected component of the bus graph is a zone. Zones are numbered $1,2,\dots$ in order of their smallest bus id.
3. **Zone graph.** For every switch row, *whatever its status*, and every extra `tie_switches` pair, add an edge between the zones of its two buses. Duplicate edges collapse, and a switch with both ends in one zone is ignored.
4. **Zone length.** $\ell_k$ is the sum of `length` over the non-switch branches inside zone $k$. A blank length counts as 0, e.g. for transformers; switch lengths are ignored.
5. **Source zone.** $z_0$ is the zone of the first bus whose `bus_type` is `SWING`, `SWING_FREE` or `IN`.

**Normally-open ties.** DistOPF drops `status = OPEN` rows when it builds `case.branch_data`. To keep normally-open tie switches as restoration paths, pass the *raw* `branch_data.csv`. The dashboard always does this. `eens_inputs` and `compute_eens` default to `case.branch_data`, which drops the ties.

**Example (`ieee123_eens`).** The feeder has 7 zones, source zone 1, and zone-graph edges $(1,2),(2,3),(2,7),(3,4),(3,6),(4,5),(5,7)$. Two of these links come from the tie switches Sw7 and Sw8. Zone lengths are 0, 3.277, 1.509, 3.505, 1.890, 0 and 1.699 km. Zones 1 and 6 have no line length, so they never fault in this model (see Section 12).

### 4.2 What happens after a fault in zone $k$ (`ZoneGraph.split`)

Remove node $k$ from $G$. This models opening every switch around the faulted zone. Then take connected components of what is left:

- $\mathcal A_k$ is the component containing $z_0$. These zones are **re-supplied** from the substation once switching is done. If $k=z_0$, then $\mathcal A_k=\varnothing$.
- Every other component $I\in\mathcal I_k$ is an **island**: it cannot reach the substation and must run on its own batteries and generation.

Timeline after a fault at the start of step $t$ (relative time $\tau=0$):

| Who | $0\le\tau<\min(D,\tau_s)$ | $\tau_s\le\tau<D$ (if $D>\tau_s$) | $\tau\ge D$ |
|---|---|---|---|
| Faulted zone $k$ | dark | dark | restored |
| Re-supplied zones $\mathcal A_k$ | dark (switching) | supplied | restored |
| Island zones $I\in\mathcal I_k$ | dark (switching) | island on batteries + PV | restored |

Everyone except the faulted zone is dark during switching. The code assumes the feeder-head breaker clears every fault, so even upstream zones see the interruption, and that islands cannot form seamlessly. If repair finishes before switching does ($D<\tau_s$), everyone is back at $D$.

### 4.3 The reachability assumption

A zone counts as re-supplied if **any** path of switches connects it to $z_0$ without passing through $k$. The code does not check:

- whether the alternate path has enough ampacity,
- whether voltages along it stay within limits,
- whether the switches are remotely controllable (they only need to be closable within $\tau_s$).

Ties therefore always help (`test_build_zone_graph_and_tie_switch`). In `ieee123_eens`, faults in zones 4, 5 and 7 leave no island at all, because the loop through the ties re-supplies everything else.

---

## 5. Fault model

The fault rate of zone $k$ is $\Lambda_k=\lambda_k\ell_k$ faults per year (`rates`). $\lambda$ can be one value for every zone or a mapping zone → rate, where zones missing from the mapping get 0 (`EENSConfig.zone_fault_rate`). The code validates that rates are $\ge0$ and raises if $\Lambda=0$.

Each zone is an independent Poisson process (Section 2.1), so:

- $P(\text{at least one fault in zone }k\text{ during step }t)=1-e^{-\Lambda_k\Delta t/8760}$ (`step_probability`);
- $P(\text{zone }k\mid\text{one fault occurs})=\Lambda_k/\Lambda$ (Section 2.2);
- expected number of faults in zone $k$ per year $=\Lambda_k$.

The code assumes one fault at a time: outages never overlap.

---

## 6. Centerpiece: energy lost in an outage of random length

Fix a fault location and a start time. Suppose we can compute $u(\tau)\ge0$, the power that would go unserved at time $\tau$ **if the outage were still on**. This is a deterministic function of the profiles and the battery state, because the operator does not know $D$ while running the island. The outage really is on at time $\tau$ only if $D>\tau$, so the energy actually lost is

$$
\text{ENS}=\int_0^\infty u(\tau)\,\mathbf 1\{D>\tau\}\,d\tau .
$$

$D$ is random, so ENS is random. Its expectation, by linearity (Section 2.3), is

$$
\boxed{\;\mathbb{E}[\text{ENS}]=\int_0^\infty u(\tau)\,\mathbb{E}\big[\mathbf 1\{D>\tau\}\big]\,d\tau=\int_0^\infty u(\tau)\,S(\tau)\,d\tau\;}
$$

**Why this is the key step.**

- **One simulation.** Without this identity you would have to simulate the island once per possible repair time and average, e.g. by Monte Carlo. With it, you simulate the island trajectory $u$ **once**, as if the outage lasted forever, and weight each instant by the probability $S(\tau)$ that the outage is still on.
- **Any distribution.** Changing the distribution only changes the weights. That is why exponential and lognormal repair times plug into the same code.

**Why "simulate once" is valid.** It relies on $u(\tau)$ not depending on $D$. Before restoration, the island's dispatch (Section 8) depends only on the past and on profiles, never on when the crew will finish; it is *non-anticipative*. After restoration $u$ is irrelevant, since the indicator is 0. So the same trajectory serves every possible $D$.

**Sanity check.** With constant $u\equiv P$, $\mathbb{E}[\text{ENS}]=P\int S=P\,\mathbb{E}[D]$: load times mean outage duration, the classical result.

**Delayed start.** If a contribution only starts after a delay $a$ (islands start after $\tau_s$), write $u(\tau)=0$ for $\tau<a$. Then $\mathbb{E}[\text{ENS}]=\int_0^\infty u(a+h)\,S(a+h)\,dh$. This is where the code's weights $S(\tau_s+h)$ come from.

---

## 7. ENS for a fault in zone $k$ at step $t$

`eens_series` computes $\text{ENS}_k(t)$ as the sum of three terms. All three use the profile look-ahead $\pi(t,h)$, the step that contains time $h$ after the start of step $t$ (`_lookahead`, Section 10.3):

$$
\pi(t,h)=t+\left\lfloor h/\Delta t+10^{-9}\right\rfloor\ \ (\text{wrapped mod }N\text{ if cyclic, else capped at }N-1).
$$

### 7.1 Faulted-zone term

Zone $k$ is dark for the whole repair time, so $u(\tau)=P_k(\tau)$ from $\tau=0$. Its own batteries and PV do not help, because the zone is isolated and de-energized. Applying Section 6:

$$
E^{f}_k(t)=\int_0^{H}P_k(t+h)\,S(h)\,dh\;\approx\;\delta\sum_{m=0}^{M-1}P_k[\pi(t,h_m)]\,S(h_m)
$$

In the code this is `(load_fault[:, i] * weight_fault).sum() * d`, with `weight_fault` $=S(h_m)$.

### 7.2 Switching term

Every other zone $j\ne k$ is dark until $\min(D,\tau_s)$, so its expected lost time is $\mathbb{E}[\min(D,\tau_s)]=\int_0^{\tau_s}S$ (Section 2.5). The code charges this time at the **step-start** load:

$$
E^{sw}_k(t)=\bar\tau_s\sum_{j\ne k}P_j[t],\qquad \bar\tau_s=\int_0^{\tau_s}S(x)\,dx .
$$

`_expected_min` computes $\bar\tau_s$ with the trapezoid rule on 51 points, and the code then evaluates `switch_hours * (load[step].sum() - load[step, i])`. For an exponential repair time, $\bar\tau_s=r(1-e^{-\tau_s/r})$; with $r=4$ h and $\tau_s=0.5$ h, $\bar\tau_s=0.4700$ h.

*Approximation:* the load during $[0,\tau_s]$ is taken as the load at the start of step $t$, even if $\tau_s$ crosses into the next step. This matters little when $\tau_s\ll\Delta t$ or the load changes slowly.

### 7.3 Island term

Each island $I\in\mathcal I_k$ starts at $\tau=\tau_s$ (if $D>\tau_s$). Its substep $m$ covers relative time $[\tau_s+m\delta,\tau_s+(m+1)\delta)$. The island's total load and available generation in that substep are

$$
P_I[m]=\sum_{j\in I}P_j[\pi(t,\tau_s+h_m)],\qquad G_I[m]=\sum_{j\in I}G_j[\pi(t,\tau_s+h_m)].
$$

`island_unserved` (Section 8) turns these into the unserved-power sequence $u_I[m]$. With the delayed-start form of Section 6:

$$
E^{isl}_k(t)=\sum_{I\in\mathcal I_k}\delta\sum_{m=0}^{M-1}u_I[m]\,S(\tau_s+h_m)
$$

In the code, `weight_island` $=S(\tau_s+h_m)$ and the sum is `(unserved * weight_island).sum() * d`.

### 7.4 Total, and a classical check

$$
\text{ENS}_k(t)=E^{f}_k(t)+E^{sw}_k(t)+E^{isl}_k(t).
$$

The re-supplied zones $\mathcal A_k$ contribute only through the switching term, because the code performs no capacity check.

**Classical check (a dark island).** Take an island without batteries, constant load $P_I$, and $H\to\infty$. Its zones lose

$$
P_I\Big(\textstyle\int_0^{\tau_s}S+\int_{\tau_s}^\infty S\Big)=P_I\,\mathbb{E}[D]
$$

by Section 2.5: the full repair time, exactly as in classical analysis. The re-supplied zones lose $P_j\,\mathbb{E}[\min(D,\tau_s)]\approx P_j\tau_s$, the classical switching-time term. So with no storage and constant loads, $\sum_k\Lambda_k\text{ENS}_k$ reproduces $\sum\lambda\,r\,L$ with switching [1]. This is verified numerically in Section 12.4.

---

## 8. Island energy balance (`island_unserved`)

### 8.1 Pooled island parameters

`eens_series` pools all batteries in the island into one equivalent battery. Batteries are first summed per zone (`zone_storage`, `zone_energy`), then per island:

| Quantity | Formula | Code |
|---|---|---|
| Usable energy above the floor | $e=\sum_{j\in I}\max\big(E_j(t)-E^{\min}_j,0\big)$, then clipped to $[0,\bar E]$ | `usable`, `min(max(...), cap)` |
| Usable capacity | $\bar E=\sum_{j\in I}(E^{\max}_j-E^{\min}_j)$ | `usable_capacity` |
| Power limit | $\bar P=\sum_{j\in I}P^{\text{bat}}_j$ | `p_max` |
| Efficiencies | $\eta=\dfrac{\sum_b \eta_b\,(E^{\max}_b-E^{\min}_b)}{\sum_b (E^{\max}_b-E^{\min}_b)}$ over batteries $b$ in $I$ | `np.average(..., weights=usable_range)` |

The efficiency is a mean weighted by usable energy range: per zone in `zone_storage`, and again across the island's zones. A weighted mean of weighted means with these weights equals the overall weighted mean. Without any usable range the code uses a plain average, which does not matter because such an island is dark.

The energy $e$ is the battery state at the **start of step $t$**. During switching the island is dark, so the batteries neither charge nor discharge before $\tau_s$.

### 8.2 The substep rule

**Grid-forming assumption.** If $\bar E\le0$ or $\bar P\le0$, the island has no battery that can form a grid. PV is assumed grid-following, so the whole island is dark: $u_I[m]=P_I[m]$ for all $m$.

Otherwise, start with $e_0=\min(\max(e,0),\bar E)$. For each substep $m=0,1,\dots,M-1$, let $n_m=P_I[m]-G_I[m]$ be the net load and apply one of two cases.

**Case A, deficit ($n_m\ge0$): discharge.**

$$
p^d_m=\min\!\Big(n_m,\ \bar P,\ \tfrac{\eta_d e_m}{\delta}\Big),\qquad e_{m+1}=e_m-\tfrac{p^d_m\,\delta}{\eta_d},\qquad s_m=n_m-p^d_m .
$$

The third limit lets the battery deliver at most what is left, accounting for discharge losses. $s_m$ is the shortfall. What happens to it depends on the island model:

- **`shed`:** the island serves what it can and sheds the rest, so $u_I[m]=s_m$ (if $s_m>10^{-9}$, else 0).
- **`collapse`:** at the first substep $m^*$ with $s_{m^*}>10^{-9}$, the whole island goes dark for the rest of the horizon. That means $u_I[m]=P_I[m]$ for all $m\ge m^*$: the full load, because the PV trips with the island.

**Case B, surplus ($n_m<0$): charge, curtail the rest.**

$$
p^c_m=\min\!\Big(-n_m,\ \bar P,\ \tfrac{\bar E-e_m}{\eta_c\delta}\Big),\qquad e_{m+1}=e_m+\eta_c\,p^c_m\,\delta,\qquad u_I[m]=0 .
$$

Any surplus beyond $p^c_m$ is curtailed, i.e. PV is spilled.

**Shed versus collapse.** Shed is optimistic: it assumes fine-grained, instant load shedding. Collapse is conservative: one shortfall loses everything, including the substep in which the battery ran out, which adds a bias of order $\delta$. It also collapses at once if $\bar P<n_0$, even with plenty of stored energy.

### 8.3 Closed forms (constant net load, exponential repair)

Take an island with constant load $P$ and generation $G$, so the net load $n=P-G>0$ is constant. Assume:

- usable energy $e$, enough power ($\bar P\ge n$) and $\eta=1$;
- exponential repair time with mean $r$;
- $H\to\infty$, $\delta\to0$, and for now $\tau_s=0$.

The battery covers the deficit for $T=e/n$ hours. (With losses, $T=\eta_d e/n$.)

**Shed.** $u(\tau)=0$ for $\tau<T$ and $u(\tau)=n$ afterwards. Then

$$
\mathbb{E}[\text{ENS}]=\int_T^\infty n\,e^{-\tau/r}\,d\tau=n\,r\,e^{-T/r}.
$$

**Collapse.** $u(\tau)=P$ (the full load) for $\tau\ge T$, so $\mathbb{E}[\text{ENS}]=P\,r\,e^{-T/r}$.

**With switching delay $\tau_s$.** The island weights are $S(\tau_s+h)=e^{-\tau_s/r}S(h)$ (memorylessness, Section 2.6). Both formulas therefore pick up a factor $e^{-\tau_s/r}$, the probability that the outage outlasts switching.

**Reading the formulas.**

- More stored energy raises $T$, which shrinks ENS *exponentially*.
- More PV lowers $n$, which both raises $T$ and lowers the shed level.
- Under collapse, PV helps only by delaying the collapse, since the lost power afterwards is the full load $P$.

**Tests.** `test_island_matches_closed_form` checks both formulas against `eens_series` with $P=1$, $G=0.5$, $e=1$, $r=2$. That gives $T=2$, shed $=0.5\cdot2\cdot e^{-1}=0.3679$ and collapse $=0.7358$ p.u.·h. Section 12 adds a second check with $\tau_s>0$.

### 8.4 Monotonicity: more storage or PV never increases ENS

**Claim.** In both island models, $u_I[m]$ is non-increasing in the initial energy $e$ and in the generation $G_I[\cdot]$.

**Proof sketch (shed).** Write the one-substep update as $e_{m+1}=F(e_m,n_m)$. Both branches can be written as min/max of terms that are monotone in the right direction:

- **Deficit:** $F=\max\big(e-n\delta/\eta_d,\ e-\bar P\delta/\eta_d,\ 0\big)$.
- **Surplus:** $F=\min\big(e-\eta_c n\delta,\ e+\eta_c\bar P\delta,\ \bar E\big)$.

Each term is nondecreasing in $e$ and non-increasing in $n$. Both branches give $F=e$ at $n=0$, so $F$ is monotone across the switch between branches.

**Induction.** Compare a run with more energy and less net load (more PV) to the base run. The first run has at least as much energy at every substep. The shortfall $s=\max\big(n-\min(\bar P,\eta_d e/\delta),0\big)$ is non-increasing in $e$ and nondecreasing in $n$, and zeroing values below $10^{-9}$ keeps it monotone.

**Collapse.** Until either run collapses, both follow the shed dynamics, so the better run still has more energy and a smaller shortfall. It therefore cannot collapse earlier. After collapse, $u_I=P_I$, which is the same in both runs because PV does not change load.

**Conclusion.** $E^{f}$ and $E^{sw}$ do not depend on storage or PV, and the weights $S\ge0$. So every $\text{ENS}_k(t)$, and hence all three outputs (nonnegative combinations), is non-increasing in stored energy and available generation. `test_eens_decreases_with_stored_energy_and_pv` tests this.

The decrease need not be strict:

- the island may never form (no battery);
- the battery may already be at $\bar E$;
- the extra energy may sit in the faulted zone.

---

## 9. Combining over fault locations: the three outputs

For each step, `eens_series` returns:

| Output | Formula | Unit | Meaning |
|---|---|---|---|
| `conditional` | $\displaystyle\sum_k\frac{\Lambda_k}{\Lambda}\,\text{ENS}_k(t)$ | p.u.·h per fault | Expected energy lost **given** a fault occurs now (Section 2.2). Does not depend on how often faults happen, only on where. |
| `step_risk` | $\displaystyle\sum_k\big(1-e^{-\Lambda_k\Delta t/8760}\big)\,\text{ENS}_k(t)$ | p.u.·h | Expected energy lost from faults **starting during this step** |
| `annualized` | $\displaystyle\sum_k\Lambda_k\,\text{ENS}_k(t)$ | p.u.·h / yr | Annual EENS **if** the system stayed in this operating state all year |
| `ens_fault_zone_<k>` | $\text{ENS}_k(t)$ | p.u.·h | Expected energy lost if zone $k$ faults now |

**How they relate.**

- $\text{annualized}=\Lambda\cdot\text{conditional}$.
- $\text{step\_risk}\approx\text{annualized}\cdot\Delta t/8760$, because $1-e^{-x}\approx x$; the relative difference is about $x/2\sim10^{-5}$.
- The code uses the probability of at least one fault per zone, rather than the expected count $\Lambda_k\Delta t/8760$. That is the one-fault-at-a-time view; the two are numerically identical for practical rates.

**Why the yearly average of `annualized` is the classical annual EENS (sketch).** Suppose the simulation covers a year, $N\Delta t=8760$ h, and assume:

- faults in zone $k$ are a constant-rate Poisson process, independent of the operating state;
- each outage starts from the planned state of that step and outages do not overlap;
- a fault anywhere inside step $t$ has the consequences computed for the start of step $t$.

In step $t$, the expected number of zone-$k$ faults is $\Lambda_k\Delta t/8760$, and each is expected to cost $\text{ENS}_k(t)$. By linearity, the expected total over the year is

$$
\mathbb{E}[\text{ENS}_\text{year}]=\sum_{t}\sum_k\frac{\Lambda_k\Delta t}{8760}\,\text{ENS}_k(t)=\frac1N\sum_t\text{annualized}(t)\approx\sum_t\text{step\_risk}(t).
$$

If the operating state never changes, this is $\sum_k\Lambda_k\text{ENS}_k$. With constant loads and no storage, that is the classical $\sum\lambda r L$ (Section 7.4).

If the profile is one representative day (24 steps), the daily mean of `annualized` is the annual EENS of a year made of identical days. Then $365\sum_t\text{step\_risk}(t)$ gives the same number to within the $1-e^{-x}\approx x$ error.

**Weather.** Making $\lambda_k$ depend on $t$ (weather-driven faults) would turn `step_risk` into a resilience-style risk measure. The code does not do this.

---

## 10. Numerics

### 10.1 Midpoint rule on substeps

All integrals over $[0,H]$ use the midpoint rule with $M=\operatorname{round}(H/\delta)$ substeps and nodes $h_m=(m+\tfrac12)\delta$ (`midpoints`).

- **Profiles are integrated exactly.** Load and PV profiles are piecewise constant on steps of length $\Delta t$. When $\Delta t$ is a multiple of $\delta$ and $\tau_s$ is too, every substep lies inside one step, so the profile itself contributes no error.
- **Only $S$ is approximated.** On each substep the error is about $\delta^3 S''/24$. For the exponential, the total relative error is about $\delta^2/(24r^2)$: $1.6\times10^{-4}$ for $\delta=0.25$ h and $r=4$ h (checked: $\delta\sum S(h_m)=3.99801$ versus $\int_0^{32}S=3.99866$).
- **Island dynamics are discrete by design.** The island balance itself is a model at resolution $\delta$. Shed handles a battery running out mid-substep exactly in average-power terms; collapse rounds the collapse to the substep start (Section 8.2).

$\bar\tau_s=\int_0^{\tau_s}S$ uses a 50-interval trapezoid, which is accurate to better than $10^{-6}$ h for the examples here.

### 10.2 Horizon truncation

Integrating only to $H$ (and only to $\tau_s+H$ for islands) drops the tail. For the faulted-zone term the error is at most

$$
\max P_k\cdot\int_H^\infty S=\max P_k\cdot\mathbb{E}[(D-H)^+].
$$

- **Exponential.** The tail is $r e^{-H/r}$, a relative error of $e^{-H/r}$. The dashboard uses $H=\max(24,8r)$ h (`eens_config`). The factor 8 gives $e^{-8}=3.4\times10^{-4}$. The 24 h floor makes islands see at least one full day/night PV cycle, and for $r\le3$ h it makes the tail even smaller.
- **Lognormal.** The tail is much heavier, and `eens_config` uses the same rule with $r$ = **median**. Computed missing fraction of $\mathbb{E}[D]$ (median 4 h, $H=32$ h):

| $\sigma$ | Mean $\mathbb{E}[D]$ | $S(H)$ | $\int_H^\infty S$ | Share of mean lost |
|---|---|---|---|---|
| 0.8 (default) | 5.51 h | $4.7\times10^{-3}$ | 0.049 h | 0.9 % |
| 1.2 | 8.22 h | $4.2\times10^{-2}$ | 1.11 h | 13.5 % |
| 1.5 | 12.3 h | $8.3\times10^{-2}$ | 4.07 h | 33 % |

So for $\sigma\gtrsim1$ the dashboard noticeably underestimates EENS (see Section 13.1, item 12). A horizon based on a quantile, e.g. the smallest $H$ with $S(H)<10^{-3}$, would bound the error uniformly.

### 10.3 Mapping substeps to simulation steps (`_lookahead`)

Relative time $h$ maps to row $t+\lfloor h/\Delta t+10^{-9}\rfloor$. The $10^{-9}$ guards against floating-point floors at exact boundaries. Past the last step there are two options:

- **`cyclic=True`:** wrap to the first step, treating the profile as periodic (e.g. a typical day). The dashboard always uses this; with $H=32$ h and a 24-step day, the look-ahead wraps into the early hours.
- **`cyclic=False`** (the `EENSConfig` default): hold the last step's values.

### 10.4 Start-of-step battery energy

A fault is placed at the **start** of step $t$, so the island starts from the energy at that moment (`stored_energy_by_step`). The Pyomo model's `soc[t]` is an **end-of-step** value and a fraction of `energy_capacity` $C$, so

$$
E(t_0)=\text{start\_soc}\cdot C,\qquad E(t)=\text{soc}[t-1]\cdot C\quad(t>t_0).
$$

### 10.5 Units

All internal quantities are p.u. and p.u.·h on `s_base`. To convert:

- kWh $=$ p.u.·h $\times s_\text{base}/10^3$ (`CaseData.kwh_per_pu`, applied by `dashboard.state.evaluate`);
- `annualized` comes out in kWh/yr;
- fault rates must be in faults per year per unit of `length` (km for converted OpenDSS cases).

### 10.6 Cost

The topology work (`split` for each zone) is done once per call. Per step, the faulted-zone and switching terms cost $O(KM)$. Islands cost a Python loop of $M$ substeps per island per fault zone. That is about $K\cdot|\mathcal I|\cdot M$ simple operations per step, e.g. $7\times1\times128$ for `ieee123_eens`.

Evaluating all 24 steps of `ieee123_eens` takes tens of milliseconds. That is why the dashboard can re-evaluate on every slider move without running an OPF.

---

## 11. Inputs from DistOPF and the dashboard

### 11.1 What DistOPF provides (`eens_inputs`, `compute_eens`)

| Input | Source | Notes |
|---|---|---|
| Zone load $P_j[t]$ | `model.p_load_nom`, summed over buses and phases in the zone (`zone_load`) | Nominal load × schedule multiplier, **before** the CVR voltage dependence. This is the load customers want, independent of the OPF voltages. |
| Zone generation $G_j[t]$ | `model.gen_p_available` (`zone_generation`) | Available power (rating × schedule), **before** any OPF curtailment. In an island, PV the grid case curtailed could be used. |
| Battery table | `battery_table`: `e_min = soc_min·C`, `e_max = soc_max·C`, `start_energy = start_soc·C`, `p_max = Σ_phases s_bat_rated`, `charge_efficiency`, `discharge_efficiency` | `min_soc`, `max_soc`, `start_soc` and the model's `soc` are fractions of `energy_capacity` $C$ (p.u.·h). |
| Stored energy $E_j(t)$ | `stored_energy_by_step` (solved model) or user-supplied | Start-of-step values, Section 10.4. |
| $\Delta t$, time labels | `model.delta_t`, `model.time_set` | |
| Line lengths $\ell$ | `branch_data["length"]` | The OpenDSS converter writes km (`_line_length_km`). Lines without a unit keep their raw value, with a warning. `ieee123_eens` converts kft with 0.3048 km/kft. |

**Two entry points.**

- **`compute_eens(result, config)`** uses a solved Pyomo result. Its battery energies follow the OPF trajectory, so the metric shows the reliability cost of the dispatch (e.g. arbitrage that empties batteries at the evening peak).
- **`eens_inputs(case)`** builds the Pyomo model **without solving**. You then supply the energies yourself.

### 11.2 How the dashboard maps controls to the calculation

`distopf eens-dashboard [CASE]` loads a built-in case whose `branch_data.csv` has a `length` column (`eens_case_names`):

- with at most 24 steps (`MAX_STEPS`);
- with the **raw** `branch_data.csv`, so OPEN tie switches count (`load_case_data`).

It never runs an OPF. The controls map to a `Scenario` and then to an `EENSConfig`:

| Control | `Scenario` field | Becomes |
|---|---|---|
| Battery table "SOC %" (and the "all batteries" slider) | `soc_percent[device]` | $E=E^{\min}+\frac{\text{pct}}{100}(E^{\max}-E^{\min})$, pct clamped to $[0,100]$, the **same at every step** (`battery_energy`, `constant_energy`). The default is each battery's `start_soc`. |
| Zone table "Faults/km/yr" (and its fill-all input) | `fault_rate[zone]` | $\lambda_k$ (mapping). Default 0.1 for every zone. |
| Repair distribution | `repair_distribution` | `exponential_survival(r)` or `lognormal_survival(r, σ)` |
| "Mean / Median repair time (h)" | `repair_time_h` (default 4) | $r$ (mean for exponential, median for lognormal) and $H=\max(24,8r)$ |
| σ (lognormal only) | `repair_sigma` (default 0.8) | $\sigma$ |
| Switching time (h) | `switching_time_h` (default 0.5) | $\tau_s$ |
| Island model | `island_model` (default `shed`) | `shed` / `collapse` |
| (fixed) | | $\delta=0.25$ h (`SUBSTEP_H`), `cyclic=True` |
| Time-step slider | | Which row of the result the KPI tiles and network figure show |

The KPI tiles show "Step risk (kWh)" (`step_risk`), "Total day risk (kWh)" (the sum of `step_risk` over all steps), "Annualized EENS (kWh/yr)", "EENS per fault (kWh)" (`conditional`), "Feeder length (km)" and "Faults per year" ($\Lambda=\sum_k\lambda_k$), all energies scaled by `kwh_per_pu`. Each tile has a hover tooltip with its explanation and equation. The network is colored by each zone's own EENS at the selected step, $\text{EENS}_j=\sum_k P_k\,\text{loss}_{kj}$ in kWh, where $\text{loss}_{kj}$ is the energy lost at zone $j$'s customers when zone $k$ faults (`ens_loss_matrices`). Outage lands on the faulted zone, switching on every other zone, and an island's shortfall is shared among its zones in proportion to their load. The zone values sum to the system EENS, $\sum_j\text{EENS}_j=\sum_k P_k\,\text{ENS}_k=$ step risk. Other options show it as a percentage of the zone's load, the loss if a zone faults ($\text{ENS}_k$), and the fault risk $\lambda_k\,\text{ENS}_k$ (kWh/yr).

The **Math** tab (`math_detail`, `math_panel`) shows the calculation at the selected step: $\lambda_k$, shares and $P_k$ per zone; the three terms of $\text{ENS}_k$ (outage, switching, island) with what is re-supplied or islanded; each zone's contribution to the three results; the full loss matrix with each zone's EENS, its load and the percentage lost; and how the inputs move the results. Its numbers come from `ens_by_zone`, the same function `eens_series` uses, so they match the tiles.

The dashboard holds the SOC **constant over the day**. Its hour-to-hour variation comes only from the load and PV profiles. It is a "what if the batteries were at X % when the fault hit" tool, not the OPF trajectory.

---

## 12. Worked example: a 3-zone chain

### 12.1 Setup

The setup follows `tests/metrics/test_eens.py`, extended with a battery and PV (script: `scratch/eens/worked_example.py`).

- **Topology.** Zones $1-2-3$ in a chain, source zone 1, no ties. Lengths are $\ell=(1,2,3)$ km and $\lambda=0.1$ faults/km/yr, so $\Lambda=(0.1,0.2,0.3)$ and $\Lambda=0.6$ faults/yr.
- **Load and PV.** Constant loads $P=(0.1,0.2,0.3)$ p.u. PV of $G_3=0.1$ p.u. in zone 3.
- **Battery.** In zone 3 only: $\bar E=1.0$ p.u.·h, $\bar P=0.5$ p.u., $\eta=1$, usable energy $e=0.5$ p.u.·h (50 %).
- **Repair and switching.** Exponential repair with $r=4$ h; $\tau_s=0.5$ h.
- **Numerics.** Dashboard settings $H=32$ h and $\delta=0.25$ h. One step, $\Delta t=1$ h.

With `s_base` = 1 MVA, 1 p.u.·h = 1000 kWh.

### 12.2 Terms, by hand

Each term uses a result from Sections 2 and 8. The hand formulas below hold for $H\to\infty$ and $\delta\to0$; the code values follow in Section 12.3. The switching hours are $\bar\tau_s=4(1-e^{-0.125})=0.47001$ h, and the island-start factor is $e^{-\tau_s/r}=e^{-0.125}=0.88250$.

**Fault in zone 1 (source zone).**

- Supplied zones: none.
- Island: $\{2,3\}$. Load $0.5$, PV $0.1$, net $n=0.4$, so the battery lasts $T=0.5/0.4=1.25$ h.
- Faulted: $0.1\cdot4=0.4$.
- Switching: $0.47001\cdot(0.2+0.3)=0.23501$.
- Island (shed): $0.8825\cdot0.4\cdot4\cdot e^{-1.25/4}=1.03304$.
- Total: $1.66804$.

**Fault in zone 2.**

- Supplied zones: $\{1\}$.
- Island: $\{3\}$. Net $n=0.2$, so $T=2.5$ h.
- Faulted: $0.8$.
- Switching: $0.47001\cdot(0.1+0.3)=0.18800$.
- Island (shed): $0.8825\cdot0.2\cdot4\cdot e^{-2.5/4}=0.37789$.
- Total: $1.36590$.

**Fault in zone 3.**

- Supplied zones: $\{1,2\}$. No islands.
- Faulted: $1.2$.
- Switching: $0.47001\cdot0.3=0.14100$.
- Total: $1.34100$.

### 12.3 Code output compared with the closed form

"Closed form" here is the code run with $H=200$ h and $\delta=0.001$ h, which matches the hand formulas to 6 digits. All values are in p.u.·h (×1000 for kWh).

| Quantity | Code ($H=32$, $\delta=0.25$) | Closed form |
|---|---|---|
| $E^f_1$, $E^{sw}_1$, $E^{isl}_1$ | 0.39980, 0.23501, 1.03240 | 0.4, 0.23501, 1.03304 |
| `ens_fault_zone_1` | 1.66720 | 1.66804 |
| `ens_fault_zone_2` | 1.36520 | 1.36590 |
| `ens_fault_zone_3` | 1.34041 | 1.34100 |
| `conditional` $=\frac{0.1\cdot1.668+0.2\cdot1.366+0.3\cdot1.341}{0.6}$ | **1.40314** (1403 kWh per fault) | 1.40381 |
| `annualized` $=0.6\times$ conditional | **0.84188** (842 kWh/yr) | 0.84229 |
| `step_risk` $\approx$ annualized$/8760$ | **$9.610\times10^{-5}$** (0.096 kWh) | $9.615\times10^{-5}$ |

The 0.05 % gap is the midpoint error and the truncated tail (Section 10).

### 12.4 Variations

**Collapse model.** The island terms become $0.8825\cdot P\cdot4\cdot e^{-T/4}$ with the full island load $P$:

- zone 1 fault: $P=0.5$, giving 1.29130;
- zone 2 fault: $P=0.3$, giving 0.56684.

The code gives `conditional` $=1.50909$ and `annualized` $=0.90545$ (fine grid: 1.50983 and 0.90590). Collapse costs about 7.5 % more than shed here.

**No battery (classical check).** Both islands are dark, and the code (fine grid) gives:

- $\text{ENS}_1=0.6\cdot4=2.4$;
- $\text{ENS}_2=(0.2+0.3)\cdot4+0.1\cdot0.47001=2.04700$;
- $\text{ENS}_3=1.2+0.3\cdot0.47001=1.34100$;
- `annualized` $=1.0517$.

These match the classical failure-mode result exactly: faulted and downstream zones are out for $r$, upstream zones for $\mathbb{E}[\min(D,\tau_s)]$. The battery at 50 % therefore cuts annualized EENS by 20 %.

**Monotonicity in stored energy.** `annualized` falls as the usable energy in zone 3 rises:

| Usable energy (p.u.·h) | 0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| `annualized` | 0.94538 | 0.88713 | 0.84188 | 0.80670 | 0.77904 |

Even at 0 the result (0.945) is below the no-battery value (1.052). The reason is that `island_unserved` treats an island as able to form whenever $\bar E>0$ and $\bar P>0$, whatever the stored energy. An **empty** battery therefore still acts as grid-former: the PV in zone 3 serves load, and under `shed` the island loses only the net load $n$ instead of the full load $P$. Whether an empty battery should count as grid-forming is a modeling choice (see Section 13.1, item 4).

---

## 13. Assumptions, limitations and possible extensions

### 13.1 Assumptions and limitations

1. **Reachability only.** A zone with any switch path to the source zone is re-supplied, after $\tau_s$, at full load. There is no check of ampacity, voltage, regulator limits, or whether the switches are remotely operable. This is optimistic when ties are weak.
2. **Every fault interrupts every zone for the switching time.** This assumes the feeder-head breaker clears every fault. Coordinated fuses or reclosers would spare upstream zones, so the switching term is conservative for them. There is also no seamless islanding or ride-through.
3. **Balanced totals.** Islands are balanced on total active power summed over phases. Phase imbalance, reactive power, and single-phase batteries serving other phases are ignored.
4. **Islands need a battery.** An island without a battery that has $\bar E>0$ and $\bar P>0$ stays dark, because PV is assumed grid-following. Conversely, an island whose battery is *empty* still forms, so its PV can serve load. Other grid-forming sources (diesel, grid-forming inverters without storage) are not represented.
5. **Pooled storage.** All batteries in an island act as one: energy and power ratings are summed. This is optimistic when one battery is empty and another full, since the empty one's $P^{\text{bat}}$ still counts. Network limits inside the island are ignored.
6. **One fault at a time, independent faults.** Outages do not overlap. Fault occurrence is independent of the operating state. Each outage starts from the planned (or slider) battery state, not from a state drained by an earlier outage.
7. **Constant fault rates.** $\lambda_k$ is constant in time. Weather-driven, time-varying rates are not modeled.
8. **Only zones with line length fault.** $\Lambda_k=\lambda_k\ell_k$, so zones with no line length (e.g. a substation zone of transformers and buses) never fault. Transformer, bus and switch failures are ignored.
9. **Repair time.** One distribution for all zones, independent of location, load and weather. The faulted zone's own storage and PV are never credited.
10. **Perfect foresight of profiles.** The island uses the simulated load and available-PV profiles over the horizon. Forecast error and PV scenarios are not modeled. After the last step the profile wraps (cyclic) or holds.
11. **Available, not dispatched, PV.** Islands use `gen_p_available`, i.e. the generation before OPF curtailment. The load is the nominal scheduled load (`p_load_nom`), without CVR.
12. **Discretization.**
    - Switching uses the step-start load.
    - Collapse loses the whole substep in which it happens.
    - The dashboard horizon $\max(24,8r)$ with $r$ the *median* truncates heavy lognormal tails (13.5 % of the mean at $\sigma=1.2$; Section 10.2).
13. **Load shedding is free and perfect** in the `shed` model: any fraction of island load can be dropped at any time. No priority or critical loads.

### 13.2 Possible extensions

- **Capacity check on the re-supply path.** A DistOPF LinDistFlow solve with a minimum-load-shed objective on $\mathcal A_k$, counting shed load as ENS. This was proposed in the design discussion and is not implemented.
- **Time-varying fault rates.** Weather-driven $\lambda_k(t)$, turning `step_risk` into a resilience metric [11, 12].
- **Per-zone repair distributions** and switching times that differ between remote and manual switches.
- **Per-phase island balance** and per-battery limits instead of pooled storage.
- **PV scenarios.** Average $\text{ENS}_k(t)$ over forecast scenarios.
- **Reliability term in the OPF objective.** Use EENS directly, which requires turning the min/max rules of Section 8.2 into constraints, e.g. with binaries or a relaxation.
- **Quantile-based horizon.** Smallest $H$ with $S(H)<\varepsilon$, instead of a multiple of $r$.

---

## 14. Glossary

- **Rate:** events per unit time (faults/yr). Not a probability.
- **Probability:** a number in $[0,1]$ attached to an event.
- **Poisson process:** model of events arriving independently at a constant average rate. The number of events in $\Delta t$ is Poisson with mean $\Lambda\Delta t$.
- **Conditional probability $P(A\mid B)$:** probability of $A$ once $B$ is known to have happened.
- **Expectation $\mathbb{E}[X]$:** probability-weighted average of $X$.
- **Indicator $\mathbf 1\{A\}$:** 1 if $A$ happens, else 0. $\mathbb{E}[\mathbf 1\{A\}]=P(A)$.
- **Linearity of expectation:** $\mathbb{E}$ of a sum or integral equals the sum or integral of the $\mathbb{E}$'s. No independence is needed.
- **Survival function $S(h)$:** $P(D>h)$, the probability that the outage is still on after $h$ hours.
- **Memoryless:** the remaining time does not depend on the time already elapsed. Only the exponential distribution (among continuous ones) has this property.
- **Exponential / lognormal:** repair-time models. The exponential is set by its mean; the lognormal by its median and log-spread $\sigma$.
- **Median:** the value with probability $\tfrac12$ on each side.
- **Zone:** part of the feeder between switches.
- **Island:** a group of zones cut off from the substation and running on local storage and generation.
- **Tie switch:** a normally-open switch that can close to re-supply zones by another path.
- **Switching time $\tau_s$:** time to isolate the fault and reconfigure.
- **Repair time $D$:** time until the faulted zone is back.
- **Grid-forming:** a source (here, a battery inverter) that can set voltage and frequency for an island. PV is assumed grid-following, needing someone else to form the grid.
- **ENS / EENS:** energy not served, and its expected value.
- **SAIFI / SAIDI / CAIDI:** IEEE 1366 customer interruption frequency, duration, and duration per interruption [3].
- **p.u. (per unit):** quantity divided by its base value (`s_base`).

---

## 15. References

Bibliographic data were verified against Crossref, and for [12] Semantic Scholar, on 2026-12-07. Characterizations of what each source covers are based on its title and abstract plus standard knowledge of the textbooks. The method in this report is not taken from any single source: the survival-weighted island integral, the per-step evaluation and the three outputs are choices specific to this implementation.

1. R. Billinton and R. N. Allan, *Reliability Evaluation of Power Systems*, 2nd ed. New York: Plenum Press (Springer), 1996. doi:10.1007/978-1-4899-1860-4. Classical failure-mode analysis of radial distribution systems: load-point $\lambda$, $r$, $U$, ENS/EENS, switching versus repair time (Sections 3.1, 7.4).
2. R. E. Brown, *Electric Power Distribution Reliability*, 2nd ed. Boca Raton, FL: CRC Press, 2008 (e-book reissue 2017). doi:10.1201/9780849375682. Distribution reliability modeling, sectionalizing and restoration switching (Section 3.1).
3. *IEEE Guide for Electric Power Distribution Reliability Indices*, IEEE Std 1366-2022. doi:10.1109/IEEESTD.2022.9955492. Definitions of SAIFI, SAIDI and CAIDI; lognormal treatment of daily reliability data in the 2.5-beta major-event-day method (Sections 2.7, 3.1).
4. Y. M. Atwa and E. F. El-Saadany, "Reliability evaluation for distribution system with renewable distributed generation during islanded mode of operation," *IEEE Trans. Power Systems*, vol. 24, no. 2, pp. 572–581, 2009. doi:10.1109/TPWRS.2009.2016458. Reliability of islands supplied by variable renewable DG (Section 3.2).
5. S. Conti, R. Nicolosi, and S. A. Rizzo, "Generalized systematic approach to assess distribution system reliability with renewable distributed generators and microgrids," *IEEE Trans. Power Delivery*, vol. 27, no. 1, pp. 261–270, 2012. doi:10.1109/TPWRD.2011.2172641. Systematic zone-based reliability with DG and microgrid islanding (Sections 3.2, 4).
6. A. Escalera, M. Prodanović, and E. D. Castronuovo, "Analytical methodology for reliability assessment of distribution networks with energy storage in islanded and emergency-tie restoration modes," *Int. J. Electrical Power & Energy Systems*, vol. 107, pp. 735–744, 2019. doi:10.1016/j.ijepes.2018.12.027. Closest prior method: storage energy versus outage duration in islands and tie restoration (Sections 3.2, 8). *The design chat listed B. Hayes as co-author; Crossref lists Castronuovo.*
7. A. Escalera, B. Hayes, and M. Prodanović, "A survey of reliability assessment techniques for modern distribution networks," *Renewable and Sustainable Energy Reviews*, vol. 91, pp. 344–357, 2018. doi:10.1016/j.rser.2018.02.031. Survey of analytical and simulation methods with DG and storage (Section 3.2).
8. Z. Bie, P. Zhang, G. Li, B. Hua, M. Meehan, and X. Wang, "Reliability evaluation of active distribution systems including microgrids," *IEEE Trans. Power Systems*, vol. 27, no. 4, pp. 2342–2350, 2012. doi:10.1109/TPWRS.2012.2202695. Splitting an active network into islands after faults (Sections 3.2, 4.2).
9. Y. Xu and C. Singh, "Power system reliability impact of energy storage integration with intelligent operation strategy," *IEEE Trans. Smart Grid*, vol. 5, no. 2, pp. 1129–1137, 2014. doi:10.1109/TSG.2013.2278482. Storage operating strategy changes reliability, the motivation for a state-dependent metric (Sections 3.2, 11.1). *The design chat gave the year as 2012; the journal version is 2014.*
10. N. D. Laws, K. Anderson, N. A. DiOrio, X. Li, and J. McLaren, "Impacts of valuing resilience on cost-optimal PV and storage systems for commercial buildings," *Renewable Energy*, vol. 127, pp. 896–909, 2018. doi:10.1016/j.renene.2018.05.011. NREL REopt work on valuing PV+storage resilience during outages (Section 3.2). *Its abstract does not describe the "outage starting at every hour" simulation mentioned in the design chat; that specific attribution is unverified.*
11. C. Chen, J. Wang, F. Qiu, and D. Zhao, "Resilient distribution system by microgrids formation after natural disasters," *IEEE Trans. Smart Grid*, vol. 7, no. 2, pp. 958–966, 2016. doi:10.1109/TSG.2015.2429653. Islanding along switch boundaries for resilience (Section 13.2).
12. K. P. Schneider, F. K. Tuffner, M. A. Elizondo, C.-C. Liu, Y. Xu, and D. Ton, "Evaluating the feasibility to use microgrids as a resiliency resource," *IEEE Trans. Smart Grid*, vol. 8, no. 2, pp. 687–696, 2017. doi:10.1109/TSG.2015.2494867. Microgrids as a resiliency resource (Section 13.2).
13. S. M. Ross, *Introduction to Probability Models*, 11th ed. Academic Press (Elsevier), 2014 (ISBN 978-0-12-407948-9). Poisson process, exponential distribution and memorylessness, $\mathbb{E}[X]=\int S$ (Section 2).
14. G. R. Grimmett and D. R. Stirzaker, *Probability and Random Processes*, 3rd ed. Oxford University Press, 2001. doi:10.1093/oso/9780198572237.001.0001. Rigorous background for Section 2 (Poisson processes, Tonelli and expectations of nonnegative variables).
