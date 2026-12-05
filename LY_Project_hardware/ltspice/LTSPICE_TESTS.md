# PulmoScan Rev A — LTspice test plan

Five focused bench netlists, one per analog sub-circuit that is worth simulating.
The digital parts (ESP32-S3, MAX30102, ICS-43434, microSD) have no usable
transistor-level SPICE model, so they are represented only as load currents where
they matter.

The files are plain SPICE netlists (`.cir`), not `.asc` schematics — they open and
run in LTspice directly and are diff-able in git. If you prefer a drawn schematic,
open the netlist, then **File ▸ Save As** and LTspice will let you build the
schematic around it; but you do not need to.

---

## 0. Using the files

Tested with **LTspice XVII** and **LTspice 24.x** (Analog Devices).

1. **File ▸ Open**, change the filter to *All files*, pick e.g. `01_psu_rail_transient.cir`.
   It opens as a netlist window.
2. Press **Run** (the little running figure), or **Simulate ▸ Run**.
3. The waveform window opens. **Right-click ▸ Add Traces** (Ctrl+A) and pick the
   nodes listed under each test below.
4. `.step` runs produce one trace per step value. **Right-click a trace label ▸
   "Select Steps"** to show/hide individual runs. Right-click the plot ▸
   *"View ▸ Select Steps"* also works.
5. Numeric results from `.meas` lines: **View ▸ SPICE Error Log** (Ctrl+L). Each
   `.meas` prints one line per step.
6. To change what is swept, edit the `.step param ... list ...` line in the
   netlist and re-run. To turn a sweep into a single run, comment the `.step`
   line with a leading `*`.

Pass/fail thresholds are collected in the table at the end.

---

## 1. `01_psu_rail_transient.cir` — bulk-capacitor sizing

**Question.** Does the +3V3 rail stay above the ESP32-S3 brown-out region when
the radio slams the supply with transmit-current bursts?

**What it models.** A stiff 3.3 V node behind the regulator's closed-loop output
impedance (Rout + Lz, tuned to 0.15 Ω at an assumed 80 kHz loop bandwidth),
feeding the output capacitor bank, with a pulsed load that steps 120 mA → 520 mA
for 4 µs every 12 µs. `Cbulk` is swept: **10 µF is the value on your original
diagram, 470 µF is the Rev A value.**

**Run.** Open, Run. It steps `Cbulk` through `10µ 100µ 220µ 470µ 1000µ`.

**Plot.** `V(rail)`.

**Read (Ctrl+L).**
- `Vmin` — lowest rail voltage in the run.
- `Vdroop` — `3.3 − Vmin`.
- `Vripple` — steady-state peak-to-peak on the rail.

**Pass criteria.**
| Metric | Target | Note |
|---|---|---|
| `Vmin` | **> 3.00 V** | keep clear of the S3 brown-out detector (configurable ≈ 2.44–3.02 V; 3.0 V is a safe design floor) |
| `Vripple` | < 50 mVpp | keeps rail noise out of the sensor and mic sub-supplies |

**Expected outcome.** 10 µF droops heavily and may cross 3.0 V; 220–470 µF brings
`Vmin` comfortably above 3.0 V with tens of millivolts of margin. Pick the
smallest `Cbulk` that clears 3.0 V with ≥ 150 mV margin, then add the 2 × 22 µF
ceramics that are already in the netlist.

**Tweak to explore.**
- `Iburst` — raise toward 0.6–0.7 A if you enable Wi-Fi as well as BLE.
- `Fbw` — lower it (e.g. `40k`) to model a slower control loop; the dip grows.
- `ESRb` — try `2m` (good polymer) vs `100m` (cheap tantalum); ESR adds a step
  to the dip that no amount of capacitance removes.

**Limitation.** This is a passive proxy for the loop, not a switching model. Once
the value is chosen, confirm with TI's TPS63021 PSpice model.

---

## 2. `02_lowbatt_dc_sweep.cir` — why it has to be a buck-boost

**Question.** As the LiPo sags from 4.2 V to 3.0 V, which regulator topologies
can still hold 3.3 V?

**What it models.** Three ideal 3.3 V regulators — buck-boost, plain buck, LDO —
each with a realistic minimum input voltage, driven by a swept battery source.

**Run.** Open, Run. `Vbat` sweeps 3.0 → 4.3 V.

**Plot.** `V(bb)`, `V(bk)`, `V(ld)` on one pane.

**Read (Ctrl+L).**
- `Vbat_buck_out` — battery voltage where a buck leaves regulation.
- `Vbat_ldo_out` — same for an LDO.

**Pass criteria.** `V(bb)` is flat at 3.3 V across the whole sweep; `V(bk)` and
`V(ld)` collapse below ≈ 3.5–3.6 V — i.e. below roughly 40–50 % state of charge.

**Expected outcome.** The plot is the one-picture argument for the TPS63021: a
buck or LDO would throw away the bottom half of every battery cycle.

**Tweak.** `Iload` — heavier load pushes the buck/LDO drop-out point higher
(more headroom needed). The buck-boost curve does not move.

---

## 3. `03_mic_ldo_psrr.cir` — microphone supply cleanliness

**Question.** After the dedicated LDO, is the ripple on the ICS-43434 supply
below the microphone's own noise floor?

**What it models.** A behavioural LDO whose supply rejection is **−70 dB at low
frequency, shelving to −30 dB above ~3 kHz** (a placeholder — swap in TPS7A20
datasheet PSRR before trusting the numbers). AC analysis injects 1 V of ripple
at the input and measures what reaches the output.

**Run.** Open, Run (this one is an `.ac` sweep, 1 Hz → 10 MHz).

**Plot.** `V(out)`. Right-click the Y-axis ▸ set to **dB**. The curve is the
feed-through; **PSRR(f) = −1 × (that dB value)**.

**Read (Ctrl+L).** `ft_100Hz`, `ft_217Hz`, `ft_1kHz`, `ft_300kHz`, `ft_2p4MHz`
— feed-through magnitudes. Convert: `PSRR_dB = −20·log10(ft)`.

**Hand-off calculation (do this once).**
1. Take your worst input ripple, e.g. **10 mVpp** at the buck switching
   frequency plus a **~30 mVpp** low-frequency envelope from load steps.
2. Multiply by the feed-through at that frequency → ripple at the mic pin.
3. ICS-43434 PSR is **−86 dBFS for 100 mVpp at 217 Hz**, so
   `output_dBFS = −86 + 20·log10(Vpp_at_mic / 0.1)`.
4. Microphone noise floor = `sensitivity + (SNR_floor_SPL − 94)` =
   `−26 + (29 − 94)` = **−91 dBFS(A)**.

**Pass criterion.** Supply-induced output **≥ 10 dB below −91 dBFS**, i.e.
< −101 dBFS. With the LDO in place this passes with large margin; the point of
the test is to show how little margin you have if the LDO is deleted and the mic
runs straight off +3V3 with a noisy load envelope.

**Time-domain variant.** Comment the `Vin ... AC 1` line, uncomment the
`Vin ... SINE(...)` line, add `.tran 0 200u 0 10n`, and add
`.meas tran ripple_out PP V(out) FROM 100u TO 200u`.

---

## 4. `04_buzzer_driver.cir` — alert buzzer stage

**Question.** Is the 2N7002 an adequate low-side switch for the buzzer, and is
the turn-off spike safely clamped?

**What it models.** GPIO → 100 Ω → gate, with a 100 kΩ gate pull-down; coil as
`Rcoil + Lcoil`; 1N4148 flyback from drain to +Vsup; 2N7002 as a level-1 NMOS
(Rds(on) ≈ 6–7 Ω at Vgs = 3.3 V). `Rcoil` is swept.

**Run.** Open, Run. Steps `Rcoil` through `8 16 32 100` Ω.

**Plot.** `I(Lc)` (coil current) and `V(d)` (drain / FET voltage).

**Read (Ctrl+L).**
- `Icoil_avg`, `Icoil_pk` — buzzer current.
- `Vds_on` — **on-state** voltage lost across the FET, measured as `MIN V(d)` in
  steady state (an `AVG` would report ~2 V because the drain sits at +Vsup for
  the whole OFF half of the cycle — that is not the on-state drop).
- `Vds_spike` — turn-off peak on the drain.
- `Pfet` — average FET dissipation.
- `Idiode_pk` — peak flyback current.

**Pass criteria.**
| Metric | Target | Consequence if failed |
|---|---|---|
| `Vds_spike` | < 40 V | 2N7002 BVdss is 60 V; the 1N4148 should clamp to ≈ Vsup + 0.9 V ≈ 4.2 V |
| `Pfet` | < 150 mW | SOT-23 limit ≈ 200 mW; above this the part runs hot |
| `Vds_on` | < 10 % of Vsup (≈ 0.33 V) | more than this and the buzzer is being starved / the FET is the load |

**Expected outcome.** At `Rcoil = 100 Ω` (small buzzer, ~33 mA) everything
passes. At `Rcoil = 8–16 Ω` (loud transducer, 150–200 mA) `Vds_on` and `Pfet`
climb — the sim is telling you to fit a **logic-level FET (DMG2302U, AO3400)**
instead, which the Python model also flags.

**Tweak.** `Lcoil` — larger inductance makes the turn-off spike sharper; confirm
the diode still clamps it. `Fpwm` — set to your buzzer's rated resonance.

---

## 5. `05_i2c_pullup_risetime.cir` — I²C pull-up selection

**Question.** One pull-up pair for the whole bus — what value, given the bus
capacitance?

**What it models.** `Vdd` → `Rp` → SDA, `Cb` to ground, an open-drain NMOS
pulling the line low with a clean gate pulse. `Rp` is swept.

**Run.** Open, Run. Steps `Rp` through `1k 2.2k 4.7k 10k`.

**Plot.** `V(sda)`.

**Read (Ctrl+L).**
- `Trise` — 0.3·Vdd → 0.7·Vdd rise time.
- `Iol` — **static** low-side sink current during the low-hold phase (≈ Vdd / Rp).
  Measured as an `AVG` over 6–9.5 µs. A `MAX Id(M1)` instead catches a
  one-timestep current spike as the ideal 150 pF bus dumps its charge into the
  FET — a simulation artifact, not the DC load. The spec number is
  `I_OL = (Vdd − Vol) / Rp`.
- `Vol` — low-level voltage (must be < 0.4 V).

**Pass criteria.**
| Bus mode | `Trise` | `Isink` |
|---|---|---|
| Standard (100 kHz) | ≤ 1000 ns | ≤ 3 mA |
| Fast (400 kHz) | ≤ 300 ns | ≤ 3 mA |

Also `Rp ≥ (Vdd − 0.4) / 3 mA ≈ 970 Ω` so the low level is valid.

**Expected outcome (with the default `Cb = 150 pF`).** 4.7 kΩ gives
`Trise ≈ 600 ns` → **passes Standard mode, fails Fast mode**. 2.2 kΩ gives
≈ 280 ns → passes Fast mode. 1 kΩ passes timing but pushes `Isink` toward
3 mA. Rev A specifies **4.7 kΩ for 100 kHz operation**, which is all the
MAX30102 / MAX17048 need; if you want 400 kHz, move to 2.2 kΩ.

**Do this for real.** Measure your actual bus capacitance (or estimate:
~10 pF per device pin + ~1 pF/cm of trace + connector) and set `Cb` before
choosing. Then unpopulate the pull-ups on any breakout modules.

---

## Summary — pass/fail thresholds

| Test | Metric | Pass | Ties to |
|---|---|---|---|
| 01 | `Vmin` on +3V3 during RF burst | > 3.00 V | review pt 4, 5 |
| 01 | steady-state rail ripple | < 50 mVpp | pt 4 |
| 02 | buck-boost output across LiPo range | flat 3.3 V, 4.2 → ~3.0 V | pt 5 |
| 03 | supply-induced mic output | < −101 dBFS (10 dB below −91 floor) | pt 2 |
| 04 | buzzer FET turn-off spike | < 40 V | pt 11 |
| 04 | buzzer FET dissipation | < 150 mW (else logic-level FET) | pt 11 |
| 04 | FET on-state drop | < ~0.33 V | pt 11 |
| 05 | I²C rise time (Standard) | ≤ 1000 ns | pt 9 |
| 05 | I²C rise time (Fast) | ≤ 300 ns | pt 9 |
| 05 | I²C driver sink current | ≤ 3 mA | pt 9 |

## What these benches deliberately do NOT cover

- **Charger behaviour, charge time, thermal fold-back (BQ24074)** — needs the
  vendor model and a thermal loop; handled arithmetically in the Python model.
- **Battery run-time / duty-cycled current budget** — Python model.
- **ESP32-S3 inference time, PSRAM bandwidth, RAM budget** — Python model.
- **Real switching behaviour / efficiency of the TPS63021 and TPS7A2033** — drop
  in TI's PSpice models for final verification; the behavioural stand-ins here
  are for sizing and sanity only.
