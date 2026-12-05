# PulmoScan Rev A — simulation

Two things live here plus the LTspice benches in `../ltspice/`:

| File | What it is |
|---|---|
| `pulmoscan_sim.py` | The Python model. All governing formulas as documented functions, a nominal-point pass/fail report, and six design-sweep plots. Importable. |
| `../pulmoscan_dashboard.html` | The same model as an interactive browser dashboard (published as a Claude artifact). Move a slider, every number and chart updates. No install. |
| `../ltspice/*.cir` + `LTSPICE_TESTS.md` | Five transistor / behavioural benches for the analog sub-circuits, with a run-and-read test plan. |

The Python file is the source of truth for the equations and constants; the
dashboard mirrors them.

## Run the Python model

```bash
cd python
python pulmoscan_sim.py            # report + sim_plots.png
python pulmoscan_sim.py --no-plot  # report only, zero dependencies
```

Plots need `numpy` and `matplotlib`:

```bash
pip install -r requirements.txt
```

## Use it as a library

```python
from pulmoscan_sim import Params, simulate, report, power_budget

p = Params(batt_capacity_mah=1200, n_frames=63, use_psram=False)
print(report(p))                     # full pass/fail report for that design point
r = simulate(p)
print(r["memory"]["fits_without_psram"])   # -> False  (Brief section 8)
```

## What each block computes

| Block | Key formulas | Ties to |
|---|---|---|
| `power_budget` | buck-boost η(I, Vin); I_batt = Vout·Iout/(η·Vbat); duty-weighted average; runtime = C·DoD / I_avg | portable device feasibility |
| `rail_transient` | ΔV = ΔI·(ESR + t_resp/C_bulk); brown-out check vs 3.0 V | review point 4 |
| `mic_supply` | LDO dropout & Tj; supply ripple → PSRR → mic PSR (−86 dBFS/100 mVpp) → dBFS vs the −91 dBFS(A) noise floor | review point 2 |
| `audio_pipeline` | frame period = hop/fs; window = N·hop/fs; coverage = min(1, window/cycle); STFT window = n_fft/fs | Brief §4.2, §5, §6 |
| `memory_budget` | ring buffer = s·fs·bytes; internal vs PSRAM occupancy; the no-PSRAM overflow | Brief §8 |
| `inference_timing` | t = MMAC / (MMAC/s); duty vs window cadence; energy per classification | Brief §8 deployment |
| `i2c_bus` | t_r = ln(7/3)·Rp·Cb; Rp_min = (Vdd−0.4)/I_OL; Rp_max = t_r,max/(ln(7/3)·Cb) | review point 9 |
| `buzzer_driver` | I = Vs/(Rcoil+Rds_on); Pd = I²·Rds_on·D; flyback clamp = Vs + Vf | review point 11 |
| `charging` | I_chg = 890/R_ISET; I_ilim = 1600/R_ILIM; load sharing; Pd = (Vin−Vbat)·I_chg; Tj = Ta + Pd·θJA | review point 6 |

## Caveats

- The buck-boost efficiency and the mic-LDO PSRR are **approximations tuned to
  datasheet points**, not vendor models. Use them for sizing and margins; use
  TI's PSpice models for sign-off (see the LTspice test plan).
- Currents per operating state are estimates — replace `i_idle_ma` /
  `i_capture_ma` with bench measurements once you have hardware.
- ESP-NN int8 throughput (`eff_mmac_per_s`) varies a lot with layer shapes;
  150 MMAC/s is a conservative starting point for weights fetched from PSRAM.
