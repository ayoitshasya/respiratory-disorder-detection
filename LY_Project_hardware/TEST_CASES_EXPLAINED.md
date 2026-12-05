# PulmoScan Rev A — every test case explained

This document walks through **every verification test run for the Rev A hardware**,
in detail: what question each test exists to answer, which parameters were held
fixed and which were swept, the governing formula (where there is one), the
numbers that came out, and what those numbers tell you about the design decision
the test was built to support.

There are two test suites:

| Suite | Where | Nature | Count |
|---|---|---|---|
| **LTspice benches** | `ltspice/*.cir` + `Test1..5_log` | Circuit-level SPICE simulation of the five analog sub-circuits | 5 tests |
| **Analytical model** | `python/pulmoscan_sim.py` | Closed-form governing equations for power, thermal, timing, memory, DSP | 9 check blocks + 6 design sweeps |

The two suites deliberately overlap on ~10 quantities so they can be
cross-checked against each other (see [Part C](#part-c--cross-validation)).

Notation: `Vdd`, `V(node)` follow the netlists. "dBFS" = decibels relative to
the ADC/PDM full-scale digital output. `θJA` = junction-to-ambient thermal
resistance.

---

## Part A — LTspice bench tests

All five benches share the same modelling philosophy:

* **Digital ICs** (ESP32-S3, MAX30102, ICS-43434, microSD) have no usable
  transistor-level SPICE model, so they appear **only as load currents**.
* **The two switching/linear regulators are behavioural stand-ins:**
  * TPS63021 buck-boost → a stiff voltage node behind its closed-loop output
    impedance (R + L).
  * TPS7A2033 LDO → a shelving PSRR transfer function.
  These are good enough for **sizing and margin**, not for sign-off. Final
  verification needs TI's PSpice models.
* **The 2N7002 MOSFET and the 1N4148 / flyback diodes are real transistor-level
  models** (level-1 NMOS + diode), because those parts *do* have usable models
  and their non-ideal behaviour is the whole point of test 04.

---

### Test 01 — `01_psu_rail_transient.cir` — bulk-capacitor sizing

**Motive.** The ESP32-S3 has a brown-out detector. When the radio fires a
transmit burst it yanks a few hundred milliamps out of the +3V3 rail in a
microsecond, faster than the regulator's control loop can respond. During that
window the **output capacitor bank alone holds the rail up**. The question:
*is the bulk capacitor big enough that the rail never dips into the brown-out
region?* A secondary question is whether the 10 µF shown on the original block
diagram was ever adequate (it was not the Rev A value).

**What is modelled.**

```
Vint(3.3 V) ── Rout 5 mΩ ── Lout 0.30 µH ── [rail] ── Cbulk(+ESR) ┐
                                              ├─ 2 × 22 µF ceramic  │
                                              ├─ 100 nF             ├─ Iload (pulsed)
                                              └────────────────────┘
```

`Lout` is chosen so the regulator's closed-loop output impedance is ≈ 0.15 Ω at
the assumed 80 kHz loop bandwidth: `Lz = 0.15 / (2π·Fbw)` ≈ 0.30 µH. This is the
"the loop cannot react inside a few µs" behaviour, captured passively.

**Parameters — fixed:**

| Param | Value | Meaning |
|---|---|---|
| `Vint` | 3.3 V | ideal regulated node behind the output impedance |
| `Rout` | 5 mΩ | DC output resistance |
| `Fbw` | 80 kHz | assumed loop bandwidth → sets `Lz` |
| `ESRb` | 10 mΩ | bulk-cap equivalent series resistance |
| ceramics | 2 × 22 µF (2 mΩ) + 100 nF | always-present HF decoupling |
| `Iidle` | 120 mA | baseline rail load |
| `Iburst` | 520 mA | peak during a transmit burst |
| pulse timing | 4 µs on, 12 µs period, 500 ns edges | models a periodic RF burst |

**Parameter — swept:** `Cbulk` ∈ {10 µF, 100 µF, 220 µF, 470 µF, 1000 µF}.
10 µF = original diagram value; 470 µF = Rev A value.

**Analysis:** `.tran 0 300µ` transient.

**Formula (the analytical companion, `rail_transient()`):**

```
ΔV = ΔI · ( ESR_total + t_response / C_bulk )
Vmin = 3.30 − ΔV
```

The capacitor supplies the load step for the ~µs the loop takes to catch up
(`t_response ≈ 1/(2π·f_bw)`); the `ESR·ΔI` term is an instantaneous voltage
floor that **no amount of capacitance can remove**.

**Measurements (`.meas`):**

* `Vmin` = `MIN V(rail)` — lowest the rail ever gets.
* `Vdroop` = `3.3 − Vmin`.
* `Vripple` = `PP V(rail)` in steady state (60 µs → 300 µs).

**Results (`Test1_log`):**

| `Cbulk` | `Vmin` | `Vdroop` | `Vripple` (pp) | Margin to 3.00 V |
|---|---|---|---|---|
| 10 µF | 3.2730 V | 27.0 mV | 35.1 mV | **+273 mV** |
| 100 µF | 3.2870 V | 13.0 mV | 13.6 mV | +287 mV |
| 220 µF | 3.2910 V | 9.0 mV | 8.8 mV | +291 mV |
| 470 µF | 3.2931 V | 6.9 mV | 6.4 mV | +293 mV |
| 1000 µF | 3.2943 V | 5.7 mV | 5.2 mV | +294 mV |

**Pass criteria:** `Vmin` > 3.00 V (brown-out design floor); `Vripple` < 50 mVpp.

**What the results tell you.**

* **Every value passes with enormous margin.** Even the 10 µF case sits 273 mV
  above the floor — because the 44 µF ceramic bank carries the fast 500 ns edge,
  and the bulk cap only has to absorb the slower burst *envelope*.
* Past ~220 µF the curve is **flat**: the remaining ~6 mV of dip is the
  `ESR·ΔI` term, and adding capacitance does nothing to it.
* **Motive satisfied:** the bulk capacitor was never the brown-out risk it
  looked like on paper. 470 µF is comfortably conservative; 100–220 µF would do.
  The test converts "add a big cap to be safe" into a defensible number and
  shows where the diminishing returns start.
* **Caveat baked into the test:** this is a passive proxy for the loop, not a
  switching model. The conclusion is re-checked once the real Wi-Fi load step
  and the TPS63021 loop bandwidth are known.

---

### Test 02 — `02_lowbatt_dc_sweep.cir` — why the 3V3 supply must be buck-boost

**Motive.** A 1S LiPo runs from 4.2 V (full) down to ~3.0 V (empty). The system
rail is 3.3 V. A **plain buck** can only step *down*, so it drops out once the
battery falls near 3.3 V + headroom; an **LDO** is similar and also burns the
difference as heat. Only a **buck-boost** can hold 3.3 V from *both* sides. This
test is the one-picture argument for choosing the TPS63021 over a cheaper
TP4056-plus-buck arrangement — it shows how much of every battery cycle the
other topologies throw away.

**What is modelled.** Three *ideal* 3.3 V regulators, each with a realistic
minimum-input rule, driven by a swept battery source:

```
Bbb  (buck-boost) : Vout = 3.3          if Vbat > 2.60,  else 0.90·Vbat
Bbk  (plain buck) : Vout = 3.3          if Vbat > 3.60,  else Vbat − 0.30
Bldo (LDO)        : Vout = 3.3          if Vbat > 3.50,  else Vbat − 0.20
```

Each drives an equal load resistor `3.3 V / Iload`.

**Parameters — fixed:** `Iload` = 150 mA (representative average rail current);
regulator drop-out thresholds as above (buck needs `Vout + 0.30 V`, LDO needs
`Vout + 0.20 V`).

**Parameter — swept:** `Vbat` from 3.0 V → 4.3 V in 10 mV steps (`.dc`).

**Formula:** none beyond the piecewise rules above. The buck/LDO drop-out points
are simply `Vbat = Vout + headroom`.

**Measurements (`.meas`):**

* `Vbat_buck_out` = battery voltage where `V(bk)` falls through 3.267 V (−1 %).
* `Vbat_ldo_out` = same for `V(ld)`.

**Results (`Test2_log`):**

| Topology | Behaviour across 3.0–4.3 V | Leaves regulation at |
|---|---|---|
| Buck-boost (Rev A) | flat 3.300 V the whole sweep | n/a (holds to ~2.5 V) |
| Plain buck | linear droop below drop-out | **Vbat = 3.567 V** |
| LDO | linear droop below drop-out | **Vbat = 3.467 V** |

**Pass criterion:** buck-boost output flat at 3.3 V across the whole LiPo range.

**What the results tell you.**

* The buck and LDO are **out of regulation above 3.5 V of battery** — that is
  roughly the 40–50 % state-of-charge point. They would be sagging for the
  entire bottom half of every discharge and dead below ~15 % SoC.
* The buck-boost line is a flat 3.300 V edge to edge.
* **Motive satisfied:** the plot is the justification for the TPS63021. Choosing
  a buck would mean either a bigger battery or half the run-time. The thresholds
  are representative, not exact (a real buck needs 0.1–0.4 V headroom depending
  on load), but the gap is far too large for that uncertainty to change the
  conclusion.

---

### Test 03 — `03_mic_ldo_psrr.cir` — microphone supply cleanliness

**Motive.** The ICS-43434 microphone captures lung sounds at ~30 dB SPL. Any
ripple that rides through on its supply pin shows up as a tone in the recording.
Rev A gives the mic its **own low-noise LDO (TPS7A2033)** instead of running it
off the shared +3V3. This test quantifies how much switching ripple and
load-step noise survives that LDO, and checks it lands **below the microphone's
own noise floor** — i.e. proves the dedicated LDO is worth the BOM line, and
shows how little margin you would have without it.

**What is modelled.** A behavioural LDO with a **shelving PSRR**: about −70 dB
of rejection at low frequency, degrading to −30 dB above a ~1–3 kHz corner. The
corner is built from a 1 nF / 53 kΩ high-pass (`≈ 3 kHz`). Output =
`3.0 V + 3.16e-4·V(ripple) + 3.16e-2·V(ripple_hp)` — i.e. a −70 dB flat path in
parallel with a −30 dB high-passed path.

> **This PSRR curve is a deliberately pessimistic stand-in.** The real TPS7A2033
> is ~70 dB at 1 kHz and ~40 dB at 1 MHz — much better. Swap the two
> feed-through gains and the corner for datasheet values before trusting exact
> numbers. The test is built to be conservative so that "passes" is safe.

**Parameters — fixed:** `Vin_dc` = 3.3 V, `Vout_n` = 3.0 V, `Imic` = 20 mA
(models 1–2 mics + margin; the ICS-43434 alone is ~0.9 mA). LF path gain
3.16e-4 (−70 dB), HF path gain 3.16e-2 (−30 dB), corner ~3 kHz.

**Parameter — swept:** frequency, `.ac dec 200 1 10Meg` (1 Hz → 10 MHz). 1 V of
ripple is injected at the input so the output magnitude *is* the feed-through.

**Formula:**

```
PSRR(f) [dB] = −20·log10( |V(out)| )            (with 1 V injected)

ripple_at_mic  = ripple_in · 10^(−PSRR/20)
output_dBFS    = −86 + 20·log10( Vpp_at_mic / 0.1 )   ← ICS-43434 PSR spec
noise_floor    = sensitivity + (SNR_floor_SPL − 94)
               = −26 + (29 − 94) = −91 dBFS(A)
margin_dB      = noise_floor − output_dBFS
```

**Measurements (`.meas ac`):** feed-through magnitude at 100 Hz, 217 Hz, 1 kHz,
300 kHz, 2.4 MHz.

**Results (`Test3_log`):**

| Frequency | Feed-through | PSRR |
|---|---|---|
| 100 Hz | −59.1 dB | 59.1 dB |
| 217 Hz | −52.7 dB | 52.7 dB |
| 1 kHz | −39.9 dB | 39.9 dB |
| 300 kHz | −29.9 dB | 29.9 dB |
| 2.4 MHz | −29.9 dB | 29.9 dB |

**Hand calculation with those numbers:**

* 10 mVpp of buck ripple at 2.4 MHz × 10^(−29.9/20) = **0.32 mVpp** at the mic pin.
* 30 mVpp low-frequency load-step envelope at ~200 Hz × 10^(−52.7/20) = **0.07 mVpp**.
* Combined ≈ 0.33 mVpp → `−86 + 20·log10(0.33e-3 / 0.1)` = **−135.7 dBFS**.
* Microphone noise floor = **−91 dBFS(A)**.
* **Margin ≈ 44.7 dB.**

**Pass criterion:** supply-induced output ≥ 10 dB below the −91 dBFS floor
(i.e. < −101 dBFS).

**What the results tell you.**

* Supply noise lands ~45 dB below the mic's own hiss — and that is with a PSRR
  curve chosen to be worse than the real part. The real LDO passes by an even
  wider margin.
* **Motive satisfied:** the dedicated LDO is not marginal; the microphone supply
  is *not* the noise risk in this design. The real risks (enclosure grounding,
  mechanical coupling into the MEMS diaphragm) are elsewhere. The test also
  implicitly shows the counter-case: delete the LDO, run the mic off a noisy
  +3V3 with a 30 mVpp load envelope, and the margin collapses toward the floor.

---

### Test 04 — `04_buzzer_driver.cir` — alert-buzzer low-side switch

**Motive.** The alert buzzer is switched by a 2N7002 MOSFET on the low side,
with a 1N4148 flyback diode across the coil. Three things must be true:
(1) the turn-off inductive spike is clamped well below the FET's 60 V limit;
(2) the FET does not overheat; (3) the FET does not waste a big chunk of the
3.3 V supply as on-state drop, starving the buzzer. This test also exists to
**demonstrate a design defect** — that the 2N7002 (a jelly-bean, not a
logic-level part) is the wrong choice for anything but a tiny buzzer.

**What is modelled.**

```
GPIO ─PULSE─ Rg 100Ω ─┬─ gate ── M1 (2N7002, level-1 NMOS)
                      ├─ Cgs 50 pF
                      └─ Rpd 100 kΩ   (gate pull-down: FET OFF while GPIO Hi-Z)

+Vsup ── Rcoil ── Lcoil 1 mH ── drain
+Vsup ◄── D1 (1N4148) ── drain     (flyback clamp)
```

`M1` is a level-1 NMOS with `Vto = 1.6 V`, tuned to `Rds(on) ≈ 6–7 Ω` at
`Vgs = 3.3 V`. `D1` is a self-contained diode model (`Is`, `Rs`, `N`, `Cjo`,
`Bv = 100`, `Tt = 6 ns`).

**Parameters — fixed:** `Vsup` = 3.3 V, `Lcoil` = 1 mH, `Fpwm` = 2700 Hz
(buzzer resonance), 50 % duty, 60 ns gate edges, `Rds(on)` ≈ 6.7 Ω.

**Parameter — swept:** `Rcoil` ∈ {8 Ω, 16 Ω, 32 Ω, 100 Ω}. 8 Ω = greedy
magnetic transducer (loud); 100 Ω = tiny buzzer.

**Analysis:** `.tran 0 3m`.

**Formulas (analytical companion, `buzzer_driver()`):**

```
I_coil     = Vsup / (Rcoil + Rds_on)
V_fet_on   = I_coil · Rds_on
P_fet      = I_coil² · Rds_on · duty
V_flyback  = Vsup + Vf_diode           (clamp voltage)
E_coil     = ½ · L · I_coil²           (energy dumped at turn-off)
```

**Measurements (`.meas`):** `Icoil_avg`, `Icoil_pk`, `Vds_on` (**MIN** V(d) in
the corrected netlist — see note), `Vds_spike` = `MAX V(d)`, `Pfet` =
`AVG(V(d)·Id(M1))`, `Idiode_pk`.

> **Measurement note.** The as-run bench used `AVG V(d)`, which reports the
> *period-average* drain voltage (~1.8–2.5 V) because the drain sits at +Vsup
> for the entire OFF half of the cycle — that is **not** the on-state drop. The
> netlist has been corrected to `MIN V(d)`. The on-state drop in the table below
> is `I_coil_pk · Rds_on`.

**Results (`Test4_log`):**

| `Rcoil` | `I_coil` avg | `I_coil` pk | On-state drop | Flyback spike | `P_fet` | `I_diode` pk |
|---|---|---|---|---|---|---|
| 8 Ω | 99 mA | 207 mA | ~1.39 V | 4.23 V | 79 mW | 207 mA |
| 16 Ω | 64 mA | 142 mA | ~0.95 V | 4.17 V | 44 mW | 142 mA |
| 32 Ω | 38 mA | 85 mA | ~0.57 V | 4.11 V | 18 mW | 85 mA |
| 100 Ω | 14 mA | 31 mA | ~0.21 V | 4.04 V | 3 mW | 31 mA |

**Pass criteria:**

| Metric | Target | Consequence if failed |
|---|---|---|
| `Vds_spike` | < 40 V | 2N7002 `BVdss` = 60 V; 1N4148 should clamp to ≈ Vsup + 0.9 V |
| `P_fet` | < 150 mW | SOT-23 limit ≈ 200 mW |
| `Vds_on` | < ~10 % of Vsup (~0.33 V) | buzzer starved / FET is the load |

**What the results tell you.**

* **Flyback clamp: PASS, every case.** The turn-off spike is held to 4.0–4.2 V
  (supply + one diode drop) against a 60 V device — the diode is doing its job,
  and `I_diode_pk` equals `I_coil_pk` exactly, as it should.
* **Dissipation: PASS, every case.** Worst is 79 mW at 8 Ω, well under the
  ~200 mW SOT-23 limit.
* **On-state drop: only the 100 Ω buzzer passes.** At 16 Ω the FET eats 0.95 V
  — 29 % of the supply — and the buzzer only sees ~2.3 V. At 8 Ω it is ~1.4 V.
* **Motive satisfied:** the flyback network is fine, but the 2N7002 is the wrong
  switch for any real transducer. Both models call for a **logic-level FET
  (DMG2302U / AO3400, `Rds(on)` ≈ 40 mΩ)**, which drops the on-state loss to a
  few millivolts. If the buzzer is a piezo type (µA-level), delete the
  transistor stage entirely and drive from the GPIO. This is BOM change #1 in
  the verification report.

---

### Test 05 — `05_i2c_pullup_risetime.cir` — I²C pull-up selection

**Motive.** The MAX30102, MAX17048, and optional IMU/OLED share one I²C bus.
Every breakout module ships with its own pull-ups; stacked in parallel they
over-load the bus and can still be too weak for the total capacitance. Rev A
specifies **one pull-up pair on the main board** and unpopulated pull-ups on the
modules. This test picks that value: strong enough that the rising edge meets
the I²C timing spec for the target bus speed, weak enough that the low-side
driver's sink current stays in spec.

**What is modelled.**

```
Vdd 3.3 V ── Rpu ──┬── SDA ── M1 (open-drain NMOS, clean gate pulse)
                   └── Cbus 150 pF ── GND
```

`M1` is a strong level-1 NMOS (`Kp = 5`) standing in for the device's
open-drain output stage.

**Parameters — fixed:** `Vdd` = 3.3 V, `Cb` = 150 pF (total: traces + every
device pin; estimate ~10 pF/pin + ~1 pF/cm trace + connector), gate pulse
5 ns edges.

**Parameter — swept:** `Rp` ∈ {1 kΩ, 2.2 kΩ, 4.7 kΩ, 10 kΩ}.

**Analysis:** `.tran 0 40µ`.

**Formulas (from UM10204 / analytical `i2c_bus()`):**

```
t_r        = ln(0.7/0.3) · Rp · Cb  = 0.8473 · Rp · Cb    (30 %→70 % of Vdd on an RC)
I_OL       = (Vdd − Vol) / Rp                              (static low-side sink)
Rp_min     = (Vdd − 0.4) / I_OL_max                        (so Vol stays valid)
Rp_max     = t_r,max / (0.8473 · Cb)                       (so the edge is fast enough)
```

**Measurements (`.meas`):**

* `Trise` = `TRIG V(sda)=0.99 TARG V(sda)=2.31` (0.3·Vdd → 0.7·Vdd).
* `Iol` = **static** sink current during the low-hold phase (6–9.5 µs `AVG`).
* `Vol` = `MIN V(sda)` — low-level voltage, must be < 0.4 V.

> **Measurement note.** The as-run bench used `MAX Id(M1)`, which caught a ~1 A
> one-timestep spike as the ideal 150 pF bus dumped its charge into the FET — a
> simulation artifact, not the DC load. The spec-relevant number is the static
> `I_OL = Vdd / Rp`; the netlist now measures that.

**Results (`Test5_log`, with static `I_OL = Vdd/Rp`):**

| `Rp` | `t_r` (measured) | `t_r` (formula) | `I_OL` static | `Vol` | Standard ≤ 1000 ns | Fast ≤ 300 ns |
|---|---|---|---|---|---|---|
| 1 kΩ | 127 ns | 127 ns | ~3.30 mA | 0.42 mV | PASS | PASS |
| 2.2 kΩ | 280 ns | 280 ns | ~1.50 mA | 0.19 mV | PASS | PASS |
| 4.7 kΩ | 598 ns | 597 ns | ~0.70 mA | 0.09 mV | PASS | **FAIL** |
| 10 kΩ | 1270 ns | 1271 ns | ~0.33 mA | 0.04 mV | **FAIL** | **FAIL** |

**Pass criteria:**

| Bus mode | `t_r` | `I_sink` |
|---|---|---|
| Standard (100 kHz) | ≤ 1000 ns | ≤ 3 mA |
| Fast (400 kHz) | ≤ 300 ns | ≤ 3 mA |

Also `Rp ≥ (Vdd − 0.4) / 3 mA ≈ 970 Ω` for a valid low level.

**What the results tell you.**

* The measured rise times match the formula `t_r = 0.8473·Rp·Cb`
  **to the nanosecond** — the SPICE run is a sanity check on the arithmetic, and
  it confirms the model.
* **4.7 kΩ** passes Standard mode with margin (598 ns) and **fails Fast mode**.
  **2.2 kΩ** passes Fast mode (280 ns). **1 kΩ** passes timing but pushes `I_OL`
  right to the 3 mA limit. **10 kΩ** is too weak even for Standard mode.
* **Motive satisfied:** Rev A uses **4.7 kΩ for a 100 kHz bus** — which is all
  the MAX30102 and MAX17048 need. If 400 kHz is ever required, move to 2.2 kΩ.
  The real bus capacitance should be measured before the final choice, and the
  breakout pull-ups must be removed. This is finding #4 in the verification
  report.

---

### LTspice pass/fail summary

| Test | Metric | Pass line | Result |
|---|---|---|---|
| 01 | rail `Vmin` during RF burst | > 3.00 V | 3.273 V worst (10 µF) — **PASS** |
| 01 | steady-state rail ripple | < 50 mVpp | 35 mVpp worst — **PASS** |
| 02 | buck-boost across LiPo range | flat 3.3 V, 4.2→3.0 V | flat 3.300 V — **PASS** |
| 03 | supply-induced mic output | < −101 dBFS | −135.7 dBFS — **PASS** (~45 dB margin) |
| 04 | buzzer FET flyback spike | < 40 V | 4.0–4.2 V — **PASS** |
| 04 | buzzer FET dissipation | < 150 mW | 79 mW worst — **PASS** |
| 04 | buzzer FET on-state drop | < ~0.33 V | 0.21 V (100 Ω) … 1.4 V (8 Ω) — **POOR below ~50 Ω → change FET** |
| 05 | I²C rise time, Standard | ≤ 1000 ns | 598 ns at 4.7 kΩ — **PASS** |
| 05 | I²C rise time, Fast | ≤ 300 ns | 598 ns at 4.7 kΩ — **FAIL** (need 2.2 kΩ) |
| 05 | I²C driver sink current | ≤ 3 mA | 0.70 mA at 4.7 kΩ — **PASS** |

---

## Part B — Analytical model check blocks (`pulmoscan_sim.py`)

Nine blocks, each implementing the governing formula for one sub-system and
printing a `[PASS]`/`[FAIL]` line. Run at the **Rev A nominal design point**
(2000 mAh cell, 60 % SoC, 10 %/70 %/20 % capture/idle/sleep duty). These cover
the budgets that were *not* taken to SPICE (run-time, memory, inference,
charging) plus analytical mirrors of the five benches.

---

### B1 — `power_budget()` — battery run-time

**Motive.** Is a hand-held, battery-powered auscultation device feasible on a
single 1S LiPo for a useful session length?

**Parameters:** `batt_capacity_mah` 2000, `batt_dod` 0.90, `batt_soc` 0.60;
state currents `i_sleep` 0.04 mA / `i_idle` 55 mA / `i_capture` 150 mA; time
fractions 0.10 / 0.70 / 0.20.

**Formulas:**

```
η(I, Vin) = Pout / (Pout + I²·R_eq·(Vout/Vin)² + P_sw·min(1, I/I_light) + Vin·Iq)
I_batt    = (Vout · I_rail) / (η · Vbat)
I_avg     = Σ(I_state · frac_state) / Σ frac_state          (duty-weighted)
runtime_h = capacity_mAh · DoD / I_batt_avg
```

**Result:** avg rail 53.5 mA, avg battery 52.2 mA (buck-boost η ≈ 93 % at
capture), **run-time ≈ 34.5 h** duty-cycled, ≈ 13.1 h continuous capture.

**What it tells you.** Battery current is *below* rail current because
`Vbat 3.87 V > Vrail 3.3 V` and the converter is efficient. 34.5 h at a 10 %
capture duty is comfortably a multi-day device. The number is **only as good as
the assumed state currents** — those must be replaced with bench measurements.
There is no hard pass line; it is a feasibility figure.

---

### B2 — `rail_transient()` — brown-out check

**Motive.** Analytical mirror of LTspice test 01 — the value that gets
cross-checked against SPICE.

**Parameters:** `load_step_a` 0.45, `c_bulk_uf` 470, `esr_total_mohm` 12,
`loop_response_us` 2.0.

**Formula:** `ΔV = ΔI·(ESR + t_resp/C_bulk)`; `Vmin = 3.30 − ΔV`;
pass if `Vmin > 3.00 V`.

**Result:** droop 7 mV → `Vmin` 3.293 V, **margin +293 mV — [PASS]**.

**What it tells you.** Matches the LTspice 470 µF case (3.2931 V) to < 1 mV. The
analytical version is the *more conservative* of the two because it counts only
the single bulk cap and ignores the ceramic bank — so the real design has more
margin than this line implies, not less.

---

### B3 — `mic_supply()` — LDO headroom, thermal, supply noise

**Motive.** Analytical mirror of LTspice test 03, plus two checks SPICE did not
do: LDO dropout headroom and junction temperature.

**Parameters:** `mic_ldo_vout` 3.00, `mic_ldo_iload_ma` 2.0,
`rail_ripple_mvpp` 10, `rail_lf_envelope_mvpp` 30, `ldo_psrr_hf_db` 30,
`ldo_psrr_lf_db` 65, `ambient_c` 25.

**Formulas:**

```
headroom  = Vrail − Vout ;   dropout = 0.17 V · (Iload / 200 mA)
Pd        = (Vrail − Vout)·Iload + Vrail·Iq ;   Tj = Ta + Pd·θJA   (θJA = 90 °C/W)
v_at_mic  = √[ (ripple_hf / 10^(PSRR_hf/20))² + (env_lf / 10^(PSRR_lf/20))² ]
out_dBFS  = −86 + 20·log10(v_at_mic / 0.1)
floor     = −26 + (29 − 94) = −91 dBFS(A)
margin    = floor − out_dBFS ;   pass if margin > 10 dB
```

**Result:** headroom 300 mV vs 2 mV dropout — **[PASS]**; `Pd` 0.8 mW,
`Tj` 25 °C — **[PASS]**; ripple at mic pin 317 µVpp; supply-induced output
**−136.0 dBFS** vs −91 dBFS floor → **margin 45.0 dB — [PASS]**.

**What it tells you.** Agrees with the SPICE bench (−135.7 dBFS / 44.7 dB). The
LDO runs stone cold and has 150× the headroom it needs. The mic supply is a
non-issue.

---

### B4 — `audio_pipeline()` — framing, cycle coverage, STFT resolution

**Motive.** Verify the mel-spectrogram front end. Two design questions: does the
analysis window cover a full breathing cycle (the Brief §5 defect was a
63-frame crop that only caught ~37 %), and is the STFT window short enough to
localise a crackle in time?

**Parameters:** `fs_hz` 16000, `hop` 256, `n_fft` 2048, `n_frames` 192
(Rev A; 63 was the defect), `n_mels` 128, `cycle_len_s` 2.71 (ICBHI mean).

**Formulas:**

```
frame_period = hop / fs                         = 16.0 ms
window_s     = n_frames · hop / fs              = 3.072 s
coverage     = min(1, window_s / cycle_len_s)   = 100 %
stft_window  = n_fft / fs                       = 128 ms
stft_bin     = fs / n_fft                       = 7.81 Hz
```

**Result:** frame period 16 ms; window 3.072 s → **100 % cycle coverage**
(63-frame reference: 37.2 %; dataset mean retained at 192 frames ≈ 92.9 %);
STFT window 128 ms / 7.81 Hz bin. **Crackle localisation: NO** — 128 ms window
is longer than a 5–100 ms crackle.

**What it tells you.** The 192-frame window fixes the Brief §5 coverage defect
outright. But it surfaces a *new* ML note: a 2048-point FFT at 16 kHz smears
transients. Fix is a parallel short-window (n_fft 512) channel — an ML-backlog
item, not a hardware change. This is finding #2 in the verification report.

---

### B5 — `memory_budget()` — internal SRAM vs PSRAM

**Motive.** Make the Brief §8 blocker literal: the model + TFLM arena + audio
buffers do **not** fit in the ESP32-S3's 512 kB internal SRAM, which is why the
Rev A part is the `-N16R8` (8 MB PSRAM) variant.

**Parameters:** `model_int8_kb` 510.5, `tflm_arena_kb` 300, `audio_ring_s` 4,
`audio_sample_bytes` 4, `ble_stack_kb` 40, `rtos_app_kb` 90, `dma_buffers_kb`
24, `app_scratch_kb` 64, `n_mels` 128, `n_frames` 192, `use_psram` True.

**Formulas:**

```
audio_ring_kb = s · fs · bytes / 1024                 = 4·16000·4/1024 = 250 kB
mel_kb        = n_mels · n_frames · feat_bytes / 1024 = 128·192·1/1024 = 24 kB
internal_used = dma + rtos + ble (+ wifi)             = 154 kB
large_block   = model + arena + ring + mel + scratch  = 1148 kB
no_psram_total = internal + large                     = 1302 kB
```

**Result:** internal 154 / 512 kB — **[PASS]**; PSRAM 1148 / 8192 kB —
**[PASS]**; **same design without PSRAM = 1302 kB into 512 kB — [FAIL]**.

**What it tells you.** The `[FAIL]` line is the point of the block: it
reproduces the Brief §8 result exactly. With PSRAM the big buffers move
off-chip and internal SRAM sits at 30 % — ~7× headroom. Part choice validated.

---

### B6 — `inference_timing()` — real-time budget

**Motive.** Can the ESP32-S3 run one classification within the cadence at which
analysis windows arrive?

**Parameters:** `model_mmac` 60, `eff_mmac_per_s` 150 (ESP-NN int8 conv on S3
with PSRAM weights — conservative), `window_overlap` 0.50.

**Formulas:**

```
t_infer       = MMAC / (MMAC/s)                    = 60 / 150 = 0.400 s
window_period = window_s · (1 − overlap)           = 3.072 · 0.5 = 1.536 s
duty          = t_infer / window_period            = 26 %   → pass if < 100 %
energy_mj     = t_infer · (i_capture − i_idle)/1000 · Vrail · 1000 = 125 mJ
```

**Result:** 400 ms per classification, 1.54 s real-time window → **duty 26 % —
[PASS]**; ~125 mJ per classification.

**What it tells you.** 26 % duty leaves room for a ~3× heavier model or more
window overlap. `eff_mmac_per_s` is layer-shape dependent, so treat 150 MMAC/s
as a starting estimate to re-measure on hardware.

---

### B7 — `i2c_bus()` — pull-up window

**Motive.** Analytical mirror of LTspice test 05; also computes the *valid
pull-up window* (min and max), which the sweep does not.

**Parameters:** `i2c_vdd` 3.30, `i2c_bus_pf` 150, `i2c_rpu_ohm` 4700,
`i2c_target_mode` "standard".

**Formulas:**

```
t_r     = ln(7/3) · Rp · Cb                    = 0.8473 · 4700 · 150e-12 = 597 ns
i_sink  = Vdd / Rp                              = 0.70 mA
Rp_min  = (Vdd − 0.4) / I_OL_max               = 2.9 / 3 mA   = 967 Ω
Rp_max  = t_r,max / (ln(7/3) · Cb)             = 1000e-9 / (0.8473·150e-12) = 7868 Ω
```

**Result:** rise time **597 ns — [PASS]** (Standard, ≤ 1000 ns); valid `Rpu`
window **967 … 7868 Ω**, and 4700 Ω is inside it — **[PASS]**; driver sink
0.70 mA.

**What it tells you.** 4.7 kΩ sits comfortably in the middle of the legal
window for a 100 kHz bus. Matches the SPICE bench (598 ns) to 1 ns.

---

### B8 — `buzzer_driver()` — low-side FET

**Motive.** Analytical mirror of LTspice test 04 at the nominal 42 Ω coil.

**Parameters:** `buz_vsupply` 3.30, `buz_coil_ohm` 42, `buz_coil_mh` 1.0,
`buz_fet_rdson_ohm` 6.0, `buz_duty` 0.50, `buz_diode_vf` 0.90.

**Formulas:**

```
I_coil     = Vsup / (Rcoil + Rds_on)     = 3.3 / 48   = 69 mA
V_fet_on   = I_coil · Rds_on             = 0.41 V   (12 % of supply)
P_fet      = I_coil² · Rds_on · duty     = 14 mW
V_flyback  = Vsup + Vf                   = 4.2 V
```

**Result:** coil 69 mA; on-state drop **0.41 V (12 % of supply)**;
`P_fet` 14 mW — **[PASS]**; flyback clamp 4.2 V — **[PASS]**;
**recommendation: use a logic-level FET (DMG2302U / AO3400)** — triggered
because on-state drop > 10 % of supply.

**What it tells you.** Consistent with the SPICE sweep points (18 mW at 32 Ω).
Even at the fairly gentle 42 Ω nominal, the 2N7002 is over the 10 %-of-supply
line — the recommendation fires. Confirms BOM change #1.

---

### B9 — `charging()` — BQ24074 charge current, power-path, thermal

**Motive.** Set the charge current and input-current-limit resistors, check the
dynamic power path (system load shares the input budget with the charger), and
check the charger does not thermally fold back.

**Parameters:** `chg_r_iset_ohm` 1130, `chg_r_ilim_ohm` 1130, `chg_vin_usb` 5.0,
`chg_sys_load_ma` 150, `batt_soc` 0.60, `ambient_c` 25.

**Formulas:**

```
I_charge_set  = 890 / R_ISET               = 0.79 A
I_input_limit = 1600 / R_ILIM              = 1.42 A
I_charge_eff  = min( I_charge_set, I_input_limit − I_sys )
charge_time_h = 1.5 · capacity_Ah / I_charge_eff        = 3.8 h
Pd            = (Vin_usb − Vbat) · I_charge_eff         = 0.96 W
Tj            = Ta + Pd · θJA               (θJA = 45 °C/W)  = 68 °C
```

**Result:** set 0.79 A, input limit 1.42 A, effective charge **0.79 A** (not
throttled by the 150 mA system load); charge time ≈ 3.8 h; `Pd` 0.96 W,
`Tj` 68 °C — **[PASS]** (limit 125 °C); input current within limit — **[PASS]**.

**What it tells you.** 0.79 A is a safe ~0.4C charge for the 2000 mAh cell.
Input current (150 mA system + 0.79 A charge = 0.94 A) stays under the 1.42 A
limit, so the charger never has to steal current from the system. Junction
temperature has 57 °C of margin. Charger sizing validated. (This block was not
taken to SPICE — it needs the vendor model and a thermal loop.)

---

### Design sweeps (`make_plots()` — `sim_plots.png`)

Six sweeps that show *sensitivity* rather than a single pass/fail point:

| # | Sweep | Independent variable | Shows |
|---|---|---|---|
| 1 | Run-time vs capture duty | `frac_capture` 0→100 % | how session length trades against how much you record; nominal 10 % marked |
| 2 | Rail `Vmin` vs bulk cap | `c_bulk_uf` 10→1500 µF (log) | the knee — where more capacitance stops helping and only ESR remains |
| 3 | Buck-boost vs buck vs LDO across SoC | state of charge 0→100 % | the topology argument (mirror of LTspice 02) |
| 4 | Cycle coverage vs window frames | `n_frames` 32→320 | the 63-frame defect (37 %) vs the 192-frame fix (100 %) |
| 5 | I²C rise time vs pull-up | `Rp` 0.5→12 kΩ, for Cb ∈ {80, 150, 300, 400 pF} | how the pull-up choice tightens as the bus grows; SM/FM limit lines |
| 6 | Memory: internal vs PSRAM vs no-PSRAM | three bars vs their capacity limits | the Brief §8 overflow and how PSRAM resolves it |

---

## Part C — Cross-validation

Every quantity both suites compute, side by side:

| Quantity | `pulmoscan_sim.py` | LTspice | Difference |
|---|---|---|---|
| Rail `Vmin`, 470 µF bulk | 3.293 V | 3.2931 V | < 1 mV |
| Rail droop, 470 µF bulk | 7.0 mV | 6.89 mV | 0.1 mV |
| Buck drop-out battery voltage | ~3.60 V | 3.567 V | 33 mV |
| LDO drop-out battery voltage | ~3.50 V | 3.467 V | 33 mV |
| Mic supply-induced output | −136.0 dBFS | −135.7 dBFS | 0.3 dB |
| Mic margin below noise floor | 45.0 dB | 44.7 dB | 0.3 dB |
| Buzzer flyback clamp voltage | 4.2 V | 4.04–4.23 V | ~0 |
| Buzzer FET dissipation (~40 mA coil) | 14 mW | 18 mW @ 32 Ω | consistent |
| I²C rise time, 4.7 kΩ / 150 pF | 597 ns | 598 ns | 1 ns |
| I²C rise time, 2.2 kΩ / 150 pF | 280 ns | 280 ns | 0 ns |

**Why this matters.** The analytical-only blocks (run-time, memory, inference,
charging) were never taken to SPICE. The fact that *every* shared quantity
agrees within measurement precision — and that where they differ (rail at tiny
bulk cap) the analytical model is the pessimistic one — is what justifies
trusting the analytical-only results.

---

## Part D — What none of these tests cover

* **Real switching behaviour / efficiency of the TPS63021 and TPS7A2033** —
  behavioural stand-ins only; drop in TI's PSpice models for sign-off.
* **Charger dynamics, charge profile, thermal fold-back of the BQ24074** —
  handled arithmetically in B9; needs the vendor model + a thermal loop for
  full verification.
* **Signal integrity of the I²S and SPI buses** — digital ICs are load currents
  only; no SI simulation was done.
* **Temperature corners** — every simulation is at 27 °C.
* **Operating-state currents** (`i_idle_ma`, `i_capture_ma`), the real Wi-Fi
  load step, the regulator loop bandwidth, and ESP-NN throughput are **datasheet
  estimates, not measurements**. Run-time, the power budget, and the rail
  transient all scale off them, so they are the first things to re-measure on
  the first hardware and re-run both models.

---

## Appendix — parameter-to-test index

| Parameter (swept) | Test | Values |
|---|---|---|
| `Cbulk` | LTspice 01 | 10 / 100 / 220 / 470 / 1000 µF |
| `Vbat` | LTspice 02 | 3.0 → 4.3 V (DC sweep) |
| frequency | LTspice 03 | 1 Hz → 10 MHz (AC sweep) |
| `Rcoil` | LTspice 04 | 8 / 16 / 32 / 100 Ω |
| `Rp` | LTspice 05 | 1 / 2.2 / 4.7 / 10 kΩ |
| `frac_capture` | sweep 1 | 0 → 100 % |
| `c_bulk_uf` | sweep 2 | 10 → 1500 µF |
| state of charge | sweep 3 | 0 → 100 % |
| `n_frames` | sweep 4 | 32 → 320 |
| `Rp` × `Cb` | sweep 5 | 0.5–12 kΩ × {80, 150, 300, 400 pF} |
