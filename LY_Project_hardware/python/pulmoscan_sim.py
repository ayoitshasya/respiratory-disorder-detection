"""
PulmoScan Rev A - system-level design simulation
================================================

Applies the governing formulas for every analog / power / timing sub-system of
the Rev A hardware and prints a pass/fail engineering report. Import the
functions, or run this file directly:

    python pulmoscan_sim.py            # nominal design point + report + plots
    python pulmoscan_sim.py --no-plot  # report only

An interactive browser version of the same model lives in
../pulmoscan_dashboard.html (published as a Claude artifact). The formulas and
constants below are the single source of truth; the dashboard mirrors them.

References are to "Semester 7 Continuation Brief - Revision 2 (Corrected)"
and to the component datasheets named in pulmoscan_hardware_rev_a.html.

Assumptions and stand-ins are called out inline. Nothing here replaces the
vendor PSpice models for regulator sign-off; it sizes parts and checks margins.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field, asdict

# ----------------------------------------------------------------------------
# Constants (with source)
# ----------------------------------------------------------------------------

V_RAIL              = 3.30      # main +3V3 rail [V]
V_BROWNOUT_TARGET   = 3.00      # design floor; ESP32-S3 BOD configurable ~2.44-3.02 V

ESP32S3_SRAM_KB     = 512       # internal SRAM on ESP32-S3
ESP32S3_PSRAM_KB    = 8192      # -N16R8 octal PSRAM
ESP32S3_CLK_HZ      = 240e6

TPS63021_FSW_HZ     = 2.4e6     # buck-boost switching frequency
TPS63021_IQ_A       = 45e-6    # quiescent current, PFM/auto
BB_R_EQ_OHM         = 0.30     # lumped conduction resistance referred to output (tuned to datasheet eta)
BB_SW_LOSS_W        = 0.030    # switching loss at full frequency (scaled down at light load)
BB_LIGHT_LOAD_A     = 0.050    # below this the part reduces switching frequency

TPS7A20_DROPOUT_AT_200MA = 0.17   # LDO dropout [V] at 200 mA
TPS7A20_NOISE_UVRMS      = 4.0    # 10 Hz - 100 kHz
TPS7A20_THETA_JA         = 90.0   # SOT-23-5, no copper pour [degC/W]
TPS7A20_IQ_A             = 50e-6

# ICS-43434 microphone
MIC_SENS_DBFS            = -26.0   # dBFS @ 94 dB SPL (1 Pa)
MIC_SNR_DBA             = 65.0     # A-weighted
MIC_PSR_DBFS_100MVPP    = -86.0    # datasheet PSR: output for 100 mVpp, 217 Hz on VDD
MIC_IDD_A               = 0.9e-3
SPL_REF_DB              = 94.0

DIODE_VF_1N4148         = 0.90     # forward drop at surge current [V]
FET_2N7002_RDSON_3V3    = 6.0      # Rds(on) at Vgs = 3.3 V [ohm]
FET_2N7002_PD_MAX_W     = 0.20     # SOT-23 dissipation limit
FET_2N7002_BVDSS        = 60.0

# I2C spec (UM10204)
I2C_TR_MAX_SM_NS  = 1000.0
I2C_TR_MAX_FM_NS  = 300.0
I2C_TR_MAX_FMP_NS = 120.0
I2C_VOL_MAX_V     = 0.40
I2C_IOL_SM_A      = 3.0e-3
I2C_IOL_FMP_A     = 20.0e-3
I2C_TR_K          = math.log(0.70 / 0.30)   # 0.3*Vdd -> 0.7*Vdd on an RC  = 0.8473

# BQ24074 charger
BQ_KSET_A_OHM   = 890.0     # I_charge = KSET / R_ISET
BQ_KILIM_A_OHM  = 1600.0    # I_inlimit = KILIM / R_ILIM
BQ_THETA_JA     = 45.0      # degC/W, QFN with pad
BQ_TJ_LIMIT_C   = 125.0

# LiPo 1S open-circuit voltage vs state of charge (approx, rested)
LIPO_SOC   = [0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
LIPO_OCV   = [3.20, 3.55, 3.68, 3.73, 3.77, 3.79, 3.82, 3.87, 3.92, 3.98, 4.06, 4.20]
LIPO_RINT_OHM = 0.12

ICBHI_CYCLE_MEAN_S = 2.71   # Brief section 5.1
ICBHI_CYCLE_MEAN_192F_RETAINED = 0.929  # Brief section 1.2 / 5.2 (dataset mean at 192 frames)


# ----------------------------------------------------------------------------
# Parameters (every knob the dashboard exposes)
# ----------------------------------------------------------------------------

@dataclass
class Params:
    # --- battery / power budget ---
    batt_capacity_mah: float = 2000.0
    batt_dod: float = 0.90                 # usable depth of discharge to the 3.0 V floor
    batt_soc: float = 0.60                 # state of charge for the "now" snapshot

    # rail currents by state, on +3V3 [mA]
    i_sleep_ma: float = 0.04
    i_idle_ma: float = 55.0               # CPU light + BLE advertising + sensors idle
    i_capture_ma: float = 150.0           # CPU 240 MHz + PSRAM + BLE + MAX30102 active + SD burst avg
    # time fractions (must sum to ~1)
    frac_capture: float = 0.10
    frac_idle: float = 0.70
    frac_sleep: float = 0.20

    # --- rail transient / bulk cap ---
    load_step_a: float = 0.45             # BLE/Wi-Fi transmit current step
    c_bulk_uf: float = 470.0
    esr_total_mohm: float = 12.0
    loop_response_us: float = 2.0         # ~ 1 / (2*pi*f_bw)

    # --- microphone LDO ---
    mic_ldo_vout: float = 3.00
    mic_ldo_iload_ma: float = 2.0         # 1 mic ~0.9 mA; 2 mA covers a second mic
    rail_ripple_mvpp: float = 10.0        # ripple presented to the LDO input
    rail_lf_envelope_mvpp: float = 30.0   # low-frequency load-step envelope on +3V3
    ldo_psrr_hf_db: float = 30.0          # LDO rejection at the buck switching frequency
    ldo_psrr_lf_db: float = 65.0          # LDO rejection in the audio band
    ambient_c: float = 25.0

    # --- audio / DSP pipeline (Brief sections 4.2, 5, 6) ---
    fs_hz: float = 16000.0
    hop: int = 256
    n_fft: int = 2048
    n_frames: int = 192                   # Rev A adopted value (63 was the defect)
    n_mels: int = 128
    cycle_len_s: float = ICBHI_CYCLE_MEAN_S
    feat_bytes: int = 1                   # 1 = int8 features, 4 = float32

    # --- memory budget (Brief section 8) ---
    model_int8_kb: float = 510.5
    tflm_arena_kb: float = 300.0
    audio_ring_s: float = 4.0
    audio_sample_bytes: int = 4           # I2S delivers 24-bit in 32-bit slots
    ble_stack_kb: float = 40.0
    wifi_enabled: bool = False
    wifi_stack_kb: float = 50.0
    rtos_app_kb: float = 90.0             # FreeRTOS heap + task stacks + .bss/.data
    dma_buffers_kb: float = 24.0          # I2S + SPI DMA descriptors/buffers (must be internal)
    app_scratch_kb: float = 64.0
    use_psram: bool = True

    # --- inference timing ---
    model_mmac: float = 60.0             # multiply-accumulates per classification [millions]
    eff_mmac_per_s: float = 150.0        # ESP-NN int8 conv throughput on S3 w/ PSRAM weights
    window_overlap: float = 0.50

    # --- I2C bus ---
    i2c_vdd: float = 3.30
    i2c_bus_pf: float = 150.0
    i2c_rpu_ohm: float = 4700.0
    i2c_target_mode: str = "standard"    # "standard" | "fast" | "fast_plus"

    # --- buzzer driver ---
    buz_vsupply: float = 3.30
    buz_coil_ohm: float = 42.0
    buz_coil_mh: float = 1.0
    buz_fet_rdson_ohm: float = FET_2N7002_RDSON_3V3
    buz_duty: float = 0.50
    buz_diode_vf: float = DIODE_VF_1N4148

    # --- charging ---
    chg_r_iset_ohm: float = 1130.0       # -> ~0.79 A
    chg_r_ilim_ohm: float = 1130.0       # -> ~1.42 A input limit
    chg_vin_usb: float = 5.0
    chg_sys_load_ma: float = 150.0


# ----------------------------------------------------------------------------
# Core formulas
# ----------------------------------------------------------------------------

def lipo_ocv(soc: float) -> float:
    """Open-circuit terminal voltage of a 1S LiPo at a given state of charge."""
    soc = min(1.0, max(0.0, soc))
    return _interp(soc, LIPO_SOC, LIPO_OCV)


def lipo_terminal_v(soc: float, i_load_a: float, r_int_ohm: float = LIPO_RINT_OHM) -> float:
    """Terminal voltage under load = OCV - I*R_internal."""
    return lipo_ocv(soc) - i_load_a * r_int_ohm


def buckboost_efficiency(i_out_a: float, vin: float, vout: float = V_RAIL) -> float:
    """
    Approximate TPS63021 efficiency.

    eta = Pout / (Pout + P_conduction + P_switching + P_quiescent)

    P_conduction scales with I^2 and, in boost mode (vin < vout), with
    (vout/vin)^2 because the inductor/switch carry the stepped-up current.
    P_switching is reduced at light load to mimic PFM frequency folding.
    Tuned to land near the datasheet curve (~93 % peak, ~90 % at 200 mA/3.7 Vin,
    ~85 % at 10 mA). Replace with the datasheet eta(I) for final numbers.
    """
    if i_out_a <= 0:
        return 0.0
    p_out = vout * i_out_a
    boost_ratio = max(vout / vin, 1.0)
    p_cond = i_out_a ** 2 * BB_R_EQ_OHM * boost_ratio ** 2
    p_sw = BB_SW_LOSS_W * min(1.0, i_out_a / BB_LIGHT_LOAD_A)
    p_q = vin * TPS63021_IQ_A
    return p_out / (p_out + p_cond + p_sw + p_q)


def battery_current_a(i_rail_a: float, vbat: float, vout: float = V_RAIL) -> float:
    """Input (battery) current for a given rail load, through the buck-boost."""
    if i_rail_a <= 0:
        return TPS63021_IQ_A
    eta = buckboost_efficiency(i_rail_a, vbat, vout)
    return (vout * i_rail_a) / (eta * vbat)


def power_budget(p: Params) -> dict:
    """Duty-cycled average current and battery run-time."""
    vbat = lipo_ocv(p.batt_soc)
    states = {
        "sleep":   (p.i_sleep_ma,   p.frac_sleep),
        "idle":    (p.i_idle_ma,    p.frac_idle),
        "capture": (p.i_capture_ma, p.frac_capture),
    }
    frac_sum = sum(f for _, f in states.values())
    rail_avg_ma = sum(i * f for i, f in states.values()) / frac_sum
    # average the *battery* current per state (efficiency is load dependent)
    batt_avg_ma = sum(
        battery_current_a(i / 1000.0, vbat) * 1000.0 * f for i, f in states.values()
    ) / frac_sum

    runtime_h = p.batt_capacity_mah * p.batt_dod / batt_avg_ma
    runtime_capture_only_h = p.batt_capacity_mah * p.batt_dod / (
        battery_current_a(p.i_capture_ma / 1000.0, vbat) * 1000.0
    )
    return {
        "vbat_v": vbat,
        "rail_avg_ma": rail_avg_ma,
        "batt_avg_ma": batt_avg_ma,
        "frac_sum": frac_sum,
        "runtime_h": runtime_h,
        "runtime_capture_only_h": runtime_capture_only_h,
        "eff_at_capture": buckboost_efficiency(p.i_capture_ma / 1000.0, vbat),
    }


def rail_transient(p: Params) -> dict:
    """
    Worst-case rail dip during a load step.

    dV = dI * ( ESR_total + t_response / C_bulk )

    The capacitor supplies the step for the ~microseconds it takes the loop to
    respond; ESR adds an instantaneous floor that capacitance cannot remove.
    """
    c = p.c_bulk_uf * 1e-6
    esr = p.esr_total_mohm * 1e-3
    t = p.loop_response_us * 1e-6
    dv = p.load_step_a * (esr + t / c)
    vmin = V_RAIL - dv
    return {
        "droop_mv": dv * 1000.0,
        "vmin_v": vmin,
        "margin_mv": (vmin - V_BROWNOUT_TARGET) * 1000.0,
        "pass": vmin > V_BROWNOUT_TARGET,
    }


def mic_supply(p: Params) -> dict:
    """LDO headroom / dissipation and supply-noise vs the microphone noise floor."""
    vin = V_RAIL
    headroom = vin - p.mic_ldo_vout
    iload = p.mic_ldo_iload_ma / 1000.0
    dropout = TPS7A20_DROPOUT_AT_200MA * (iload / 0.2)
    pd = (vin - p.mic_ldo_vout) * iload + vin * TPS7A20_IQ_A
    tj = p.ambient_c + pd * TPS7A20_THETA_JA

    # supply ripple -> mic pin -> equivalent output level
    hf_at_mic = p.rail_ripple_mvpp / (10 ** (p.ldo_psrr_hf_db / 20.0))
    lf_at_mic = p.rail_lf_envelope_mvpp / (10 ** (p.ldo_psrr_lf_db / 20.0))
    vpp_at_mic = math.sqrt(hf_at_mic ** 2 + lf_at_mic ** 2) / 1000.0  # V

    out_dbfs = MIC_PSR_DBFS_100MVPP + 20 * math.log10(max(vpp_at_mic, 1e-12) / 0.1)
    floor_spl = SPL_REF_DB - MIC_SNR_DBA                 # 29 dB SPL(A)
    floor_dbfs = MIC_SENS_DBFS + (floor_spl - SPL_REF_DB)  # -91 dBFS
    margin_db = floor_dbfs - out_dbfs

    return {
        "headroom_mv": headroom * 1000.0,
        "dropout_mv": dropout * 1000.0,
        "headroom_ok": headroom > dropout,
        "pd_mw": pd * 1000.0,
        "tj_c": tj,
        "tj_ok": tj < 125.0,
        "ripple_at_mic_uvpp": vpp_at_mic * 1e6,
        "supply_out_dbfs": out_dbfs,
        "noise_floor_dbfs": floor_dbfs,
        "margin_db": margin_db,
        "pass": margin_db > 10.0,
    }


def audio_pipeline(p: Params) -> dict:
    """Framing / coverage / STFT resolution for the mel-spectrogram front end."""
    frame_period_s = p.hop / p.fs_hz
    window_s = p.n_frames * p.hop / p.fs_hz
    coverage = min(1.0, window_s / p.cycle_len_s)
    stft_window_ms = p.n_fft / p.fs_hz * 1000.0
    stft_freq_hz = p.fs_hz / p.n_fft

    # Brief section 5: the 63-frame crop kept ~37 % of the mean cycle
    cov_63 = min(1.0, 63 * p.hop / p.fs_hz / ICBHI_CYCLE_MEAN_S)
    cov_192 = min(1.0, 192 * p.hop / p.fs_hz / ICBHI_CYCLE_MEAN_S)

    return {
        "frame_period_ms": frame_period_s * 1000.0,
        "window_s": window_s,
        "coverage_frac": coverage,
        "coverage_pct": coverage * 100.0,
        "stft_window_ms": stft_window_ms,
        "stft_freq_hz": stft_freq_hz,
        "crackle_localizable": stft_window_ms < 100.0,  # crackles are 5-100 ms
        "coverage_63f_pct": cov_63 * 100.0,
        "coverage_192f_pct": cov_192 * 100.0,
        "dataset_mean_retained_192f_pct": ICBHI_CYCLE_MEAN_192F_RETAINED * 100.0,
    }


def memory_budget(p: Params) -> dict:
    """
    Internal-SRAM vs PSRAM occupancy. Demonstrates the Brief section 8 result:
    without PSRAM the model + arena + buffers overflow the 512 kB internal SRAM.
    """
    ap = audio_pipeline(p)
    audio_ring_kb = p.audio_ring_s * p.fs_hz * p.audio_sample_bytes / 1024.0
    mel_kb = p.n_mels * p.n_frames * p.feat_bytes / 1024.0

    internal_kb = (
        p.dma_buffers_kb + p.rtos_app_kb + p.ble_stack_kb
        + (p.wifi_stack_kb if p.wifi_enabled else 0.0)
    )
    large_kb = p.model_int8_kb + p.tflm_arena_kb + audio_ring_kb + mel_kb + p.app_scratch_kb

    if p.use_psram:
        internal_used = internal_kb
        psram_used = large_kb
    else:
        internal_used = internal_kb + large_kb
        psram_used = 0.0

    without_psram_total = internal_kb + large_kb

    return {
        "audio_ring_kb": audio_ring_kb,
        "mel_kb": mel_kb,
        "internal_used_kb": internal_used,
        "internal_free_kb": ESP32S3_SRAM_KB - internal_used,
        "internal_ok": internal_used < ESP32S3_SRAM_KB * 0.85,
        "psram_used_kb": psram_used,
        "psram_ok": psram_used < ESP32S3_PSRAM_KB * 0.85,
        "without_psram_total_kb": without_psram_total,
        "fits_without_psram": without_psram_total < ESP32S3_SRAM_KB,
        "stft_window_ms": ap["stft_window_ms"],
    }


def inference_timing(p: Params) -> dict:
    """Time per classification vs the real-time budget set by the window cadence."""
    t_inf_s = (p.model_mmac / p.eff_mmac_per_s)
    ap = audio_pipeline(p)
    window_period_s = ap["window_s"] * (1.0 - p.window_overlap)
    duty = t_inf_s / window_period_s if window_period_s > 0 else float("inf")

    # extra energy per classification (capture-state current minus idle baseline)
    di_ma = max(p.i_capture_ma - p.i_idle_ma, 0.0)
    energy_mj = t_inf_s * (di_ma / 1000.0) * V_RAIL * 1000.0

    return {
        "t_infer_ms": t_inf_s * 1000.0,
        "window_period_s": window_period_s,
        "realtime_duty": duty,
        "realtime_ok": duty < 1.0,
        "energy_per_class_mj": energy_mj,
    }


def i2c_bus(p: Params) -> dict:
    """Rise time, sink current and the valid pull-up window (UM10204)."""
    cb = p.i2c_bus_pf * 1e-12
    rp = p.i2c_rpu_ohm
    tr_ns = I2C_TR_K * rp * cb * 1e9
    isink_ma = p.i2c_vdd / rp * 1000.0
    rp_min = (p.i2c_vdd - I2C_VOL_MAX_V) / I2C_IOL_SM_A

    tr_max = {
        "standard": I2C_TR_MAX_SM_NS,
        "fast": I2C_TR_MAX_FM_NS,
        "fast_plus": I2C_TR_MAX_FMP_NS,
    }[p.i2c_target_mode]
    iol = I2C_IOL_FMP_A if p.i2c_target_mode == "fast_plus" else I2C_IOL_SM_A
    rp_min = (p.i2c_vdd - I2C_VOL_MAX_V) / iol
    rp_max = tr_max * 1e-9 / (I2C_TR_K * cb)

    return {
        "t_rise_ns": tr_ns,
        "t_rise_max_ns": tr_max,
        "i_sink_ma": isink_ma,
        "rpu_min_ohm": rp_min,
        "rpu_max_ohm": rp_max,
        "in_window": rp_min <= rp <= rp_max,
        "pass": (tr_ns <= tr_max) and (rp >= rp_min),
    }


def buzzer_driver(p: Params) -> dict:
    """Low-side FET switch: current, on-state drop, dissipation, flyback clamp."""
    r_total = p.buz_coil_ohm + p.buz_fet_rdson_ohm
    i_coil = p.buz_vsupply / r_total
    v_fet_on = i_coil * p.buz_fet_rdson_ohm
    v_buzzer = i_coil * p.buz_coil_ohm
    pd_fet = i_coil ** 2 * p.buz_fet_rdson_ohm * p.buz_duty
    flyback_v = p.buz_vsupply + p.buz_diode_vf
    l_energy_uj = 0.5 * (p.buz_coil_mh * 1e-3) * i_coil ** 2 * 1e6

    needs_logic_fet = (pd_fet > 0.05) or (v_fet_on > 0.10 * p.buz_vsupply)
    return {
        "i_coil_ma": i_coil * 1000.0,
        "v_fet_on_v": v_fet_on,
        "v_buzzer_v": v_buzzer,
        "pd_fet_mw": pd_fet * 1000.0,
        "pd_ok": pd_fet < FET_2N7002_PD_MAX_W * 0.75,
        "flyback_clamp_v": flyback_v,
        "clamp_ok": flyback_v < FET_2N7002_BVDSS * 0.8,
        "l_energy_uj": l_energy_uj,
        "recommend_logic_level_fet": needs_logic_fet,
    }


def charging(p: Params) -> dict:
    """BQ24074 charge current, dynamic power-path sharing, charge time, thermal."""
    i_chg_set = BQ_KSET_A_OHM / p.chg_r_iset_ohm
    i_ilim = BQ_KILIM_A_OHM / p.chg_r_ilim_ohm
    i_sys = p.chg_sys_load_ma / 1000.0
    i_chg_eff = max(0.0, min(i_chg_set, i_ilim - i_sys))

    vbat = lipo_terminal_v(p.batt_soc, i_chg_eff)
    charge_time_h = (1.5 * p.batt_capacity_mah / 1000.0 / i_chg_eff) if i_chg_eff > 0 else float("inf")
    pd = (p.chg_vin_usb - vbat) * i_chg_eff
    tj = p.ambient_c + pd * BQ_THETA_JA

    return {
        "i_chg_set_a": i_chg_set,
        "i_inlimit_a": i_ilim,
        "i_chg_effective_a": i_chg_eff,
        "shared_with_system": i_chg_eff < i_chg_set - 1e-6,
        "charge_time_h": charge_time_h,
        "charger_pd_w": pd,
        "charger_tj_c": tj,
        "thermal_limited": tj > BQ_TJ_LIMIT_C,
        "input_ok": (i_sys + i_chg_eff) <= i_ilim + 1e-6,
    }


def simulate(p: Params) -> dict:
    return {
        "power": power_budget(p),
        "rail": rail_transient(p),
        "mic": mic_supply(p),
        "audio": audio_pipeline(p),
        "memory": memory_budget(p),
        "inference": inference_timing(p),
        "i2c": i2c_bus(p),
        "buzzer": buzzer_driver(p),
        "charging": charging(p),
    }


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------

def _interp(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + t * (ys[i] - ys[i - 1])
    return ys[-1]


def _mark(ok: bool) -> str:
    return "[PASS]" if ok else "[FAIL]"


def report(p: Params, r: dict | None = None) -> str:
    r = r or simulate(p)
    L = []
    add = L.append

    add("=" * 74)
    add("PulmoScan Rev A  -  design simulation report")
    add("=" * 74)

    pw = r["power"]
    add("\n-- POWER & RUN-TIME ------------------------------------------------")
    add(f"  Battery                 : {p.batt_capacity_mah:.0f} mAh, SoC {p.batt_soc*100:.0f}% -> {pw['vbat_v']:.2f} V")
    add(f"  Duty (capture/idle/sleep): {p.frac_capture:.2f} / {p.frac_idle:.2f} / {p.frac_sleep:.2f}")
    add(f"  Average rail current    : {pw['rail_avg_ma']:.1f} mA")
    add(f"  Average battery current : {pw['batt_avg_ma']:.1f} mA  (buck-boost eta at capture {pw['eff_at_capture']*100:.1f}%)")
    add(f"  Run-time, duty-cycled   : {pw['runtime_h']:.1f} h")
    add(f"  Run-time, capture 100%  : {pw['runtime_capture_only_h']:.1f} h")
    if abs(pw["frac_sum"] - 1.0) > 0.01:
        add(f"  NOTE: time fractions sum to {pw['frac_sum']:.2f}, not 1.0 (normalised in the math)")

    rt = r["rail"]
    add("\n-- +3V3 RAIL TRANSIENT (bulk cap) --------------------------------")
    add(f"  Load step               : {p.load_step_a*1000:.0f} mA")
    add(f"  C_bulk / ESR / t_resp   : {p.c_bulk_uf:.0f} uF / {p.esr_total_mohm:.0f} mOhm / {p.loop_response_us:.1f} us")
    add(f"  Worst-case droop        : {rt['droop_mv']:.0f} mV  ->  Vmin {rt['vmin_v']:.3f} V")
    add(f"  Margin to {V_BROWNOUT_TARGET:.2f} V floor  : {rt['margin_mv']:.0f} mV      {_mark(rt['pass'])}")

    mc = r["mic"]
    add("\n-- MICROPHONE SUPPLY (TPS7A2033 -> ICS-43434) -------------------")
    add(f"  Headroom / dropout      : {mc['headroom_mv']:.0f} mV / {mc['dropout_mv']:.0f} mV   {_mark(mc['headroom_ok'])}")
    add(f"  LDO dissipation / Tj    : {mc['pd_mw']:.1f} mW / {mc['tj_c']:.0f} C   {_mark(mc['tj_ok'])}")
    add(f"  Ripple reaching mic pin : {mc['ripple_at_mic_uvpp']:.1f} uVpp")
    add(f"  Supply-induced output   : {mc['supply_out_dbfs']:.1f} dBFS   (mic noise floor {mc['noise_floor_dbfs']:.0f} dBFS)")
    add(f"  Margin below floor      : {mc['margin_db']:.1f} dB       {_mark(mc['pass'])}")

    au = r["audio"]
    add("\n-- AUDIO / DSP PIPELINE (Brief 4.2 / 5 / 6) --------------------")
    add(f"  Frame period            : {au['frame_period_ms']:.2f} ms   (hop {p.hop} / fs {p.fs_hz:.0f})")
    add(f"  Analysis window         : {p.n_frames} frames = {au['window_s']:.3f} s")
    add(f"  Cycle coverage          : {au['coverage_pct']:.1f}%  of a {p.cycle_len_s:.2f} s cycle")
    add(f"    reference: 63f -> {au['coverage_63f_pct']:.1f}% , 192f -> {au['coverage_192f_pct']:.1f}% "
        f"(dataset mean at 192f ~ {au['dataset_mean_retained_192f_pct']:.1f}%)")
    add(f"  STFT window / bin       : {au['stft_window_ms']:.1f} ms / {au['stft_freq_hz']:.2f} Hz")
    add(f"  Crackle (5-100 ms) localizable in that window : "
        f"{'yes' if au['crackle_localizable'] else 'NO - window longer than a crackle'}")

    mm = r["memory"]
    add("\n-- MEMORY BUDGET (ESP32-S3, Brief 8) --------------------------")
    add(f"  Audio ring buffer       : {mm['audio_ring_kb']:.0f} kB   ({p.audio_ring_s:.0f} s @ {p.audio_sample_bytes} B/sample)")
    add(f"  Mel feature buffer      : {mm['mel_kb']:.1f} kB")
    add(f"  Internal SRAM used      : {mm['internal_used_kb']:.0f} / {ESP32S3_SRAM_KB} kB   {_mark(mm['internal_ok'])}")
    if p.use_psram:
        add(f"  PSRAM used              : {mm['psram_used_kb']:.0f} / {ESP32S3_PSRAM_KB} kB   {_mark(mm['psram_ok'])}")
    add(f"  Same design w/o PSRAM   : {mm['without_psram_total_kb']:.0f} kB into {ESP32S3_SRAM_KB} kB   "
        f"{_mark(mm['fits_without_psram'])}  <- this is the Brief 8 result")

    inf = r["inference"]
    add("\n-- INFERENCE TIMING ------------------------------------------")
    add(f"  Model / throughput      : {p.model_mmac:.0f} MMAC / {p.eff_mmac_per_s:.0f} MMAC/s")
    add(f"  Time per classification : {inf['t_infer_ms']:.0f} ms")
    add(f"  Real-time budget        : {inf['window_period_s']:.2f} s per window  -> duty {inf['realtime_duty']*100:.0f}%   {_mark(inf['realtime_ok'])}")
    add(f"  Energy per classification: {inf['energy_per_class_mj']:.0f} mJ")

    ic = r["i2c"]
    add("\n-- I2C BUS (pull-up sizing) --------------------------------")
    add(f"  Vdd / Cbus / Rpu        : {p.i2c_vdd:.2f} V / {p.i2c_bus_pf:.0f} pF / {p.i2c_rpu_ohm:.0f} Ohm")
    add(f"  Target mode             : {p.i2c_target_mode}  (t_r max {ic['t_rise_max_ns']:.0f} ns)")
    add(f"  Rise time               : {ic['t_rise_ns']:.0f} ns       {_mark(ic['t_rise_ns'] <= ic['t_rise_max_ns'])}")
    add(f"  Valid Rpu window        : {ic['rpu_min_ohm']:.0f} .. {ic['rpu_max_ohm']:.0f} Ohm   {_mark(ic['in_window'])}")
    add(f"  Driver sink current     : {ic['i_sink_ma']:.2f} mA")

    bz = r["buzzer"]
    add("\n-- BUZZER DRIVER (2N7002 low-side) -------------------------")
    add(f"  Coil / FET Rds(on)      : {p.buz_coil_ohm:.0f} Ohm / {p.buz_fet_rdson_ohm:.1f} Ohm")
    add(f"  Coil current            : {bz['i_coil_ma']:.0f} mA")
    add(f"  FET on-state drop       : {bz['v_fet_on_v']:.2f} V  ({bz['v_fet_on_v']/p.buz_vsupply*100:.0f}% of supply)")
    add(f"  FET dissipation         : {bz['pd_fet_mw']:.0f} mW   {_mark(bz['pd_ok'])}")
    add(f"  Flyback clamp voltage   : {bz['flyback_clamp_v']:.1f} V   {_mark(bz['clamp_ok'])}")
    if bz["recommend_logic_level_fet"]:
        add("  RECOMMENDATION          : use a logic-level FET (DMG2302U / AO3400) - "
            "the 2N7002 drops/dissipates too much here")

    cg = r["charging"]
    add("\n-- CHARGING (BQ24074) -------------------------------------")
    add(f"  R_ISET / R_ILIM         : {p.chg_r_iset_ohm:.0f} / {p.chg_r_ilim_ohm:.0f} Ohm")
    add(f"  Set charge / input limit: {cg['i_chg_set_a']:.2f} A / {cg['i_inlimit_a']:.2f} A")
    add(f"  Effective charge current: {cg['i_chg_effective_a']:.2f} A"
        + ("  (reduced - sharing with system load)" if cg["shared_with_system"] else ""))
    add(f"  Charge time (approx)    : {cg['charge_time_h']:.1f} h")
    add(f"  Charger dissipation / Tj: {cg['charger_pd_w']:.2f} W / {cg['charger_tj_c']:.0f} C   {_mark(not cg['thermal_limited'])}")
    add(f"  Input current within limit                    {_mark(cg['input_ok'])}")

    add("\n" + "=" * 74)
    fails = _collect_fails(r)
    if fails:
        add("OVERALL: FAIL - " + ", ".join(fails))
    else:
        add("OVERALL: all checked margins pass at this design point")
    add("=" * 74)
    return "\n".join(L)


def _collect_fails(r: dict) -> list[str]:
    f = []
    if not r["rail"]["pass"]:
        f.append("rail brown-out")
    if not r["mic"]["pass"]:
        f.append("mic supply noise")
    if not r["mic"]["headroom_ok"]:
        f.append("mic LDO headroom")
    if not r["memory"]["internal_ok"]:
        f.append("internal SRAM")
    if r["memory"].get("psram_used_kb", 0) and not r["memory"]["psram_ok"]:
        f.append("PSRAM")
    if not r["inference"]["realtime_ok"]:
        f.append("inference too slow")
    if not r["i2c"]["pass"]:
        f.append("I2C rise time")
    if not r["buzzer"]["clamp_ok"]:
        f.append("buzzer flyback")
    if not r["buzzer"]["pd_ok"]:
        f.append("buzzer FET dissipation")
    if r["charging"]["thermal_limited"]:
        f.append("charger thermal")
    return f


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

def make_plots(p: Params, path: str = "sim_plots.png") -> str | None:
    try:
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print(f"(plots skipped: {e})")
        return None

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("PulmoScan Rev A - design sweeps", fontweight="bold")

    # 1. run-time vs capture duty
    duties = np.linspace(0.0, 1.0, 60)
    rts = []
    for d in duties:
        q = Params(**{**asdict(p), "frac_capture": d, "frac_idle": 1 - d, "frac_sleep": 0.0})
        rts.append(power_budget(q)["runtime_h"])
    ax[0, 0].plot(duties * 100, rts)
    ax[0, 0].axvline(p.frac_capture * 100, ls="--", c="k", lw=0.8)
    ax[0, 0].set_xlabel("time spent capturing + inferring  [%]")
    ax[0, 0].set_ylabel("battery run-time  [h]")
    ax[0, 0].set_title(f"Run-time vs duty ({p.batt_capacity_mah:.0f} mAh)")
    ax[0, 0].grid(alpha=0.3)

    # 2. rail Vmin vs bulk capacitance
    caps = np.logspace(1, 3.2, 60)  # 10 uF .. ~1500 uF
    vmins = []
    for c in caps:
        q = Params(**{**asdict(p), "c_bulk_uf": float(c)})
        vmins.append(rail_transient(q)["vmin_v"])
    ax[0, 1].semilogx(caps, vmins)
    ax[0, 1].axhline(V_BROWNOUT_TARGET, c="r", lw=1, label=f"{V_BROWNOUT_TARGET} V floor")
    ax[0, 1].axvline(p.c_bulk_uf, ls="--", c="k", lw=0.8)
    ax[0, 1].set_xlabel("bulk capacitance  [uF]")
    ax[0, 1].set_ylabel("rail Vmin during load step  [V]")
    ax[0, 1].set_title("Rail dip vs bulk cap")
    ax[0, 1].legend()
    ax[0, 1].grid(alpha=0.3, which="both")

    # 3. buck-boost vs buck vs LDO across SoC
    socs = np.linspace(0.0, 1.0, 80)
    i_load = p.i_capture_ma / 1000.0
    bb, bk, ldo, vt = [], [], [], []
    for s in socs:
        v = lipo_terminal_v(s, i_load)
        vt.append(v)
        bb.append(3.3 if v > 2.6 else 0.9 * v)
        bk.append(3.3 if v > 3.6 else v - 0.3)
        ldo.append(3.3 if v > 3.5 else v - 0.2)
    ax[0, 2].plot(socs * 100, bb, label="buck-boost (Rev A)")
    ax[0, 2].plot(socs * 100, bk, label="plain buck")
    ax[0, 2].plot(socs * 100, ldo, label="LDO")
    ax[0, 2].plot(socs * 100, vt, ":", c="grey", label="battery terminal")
    ax[0, 2].set_xlabel("state of charge  [%]")
    ax[0, 2].set_ylabel("+3V3 output  [V]")
    ax[0, 2].set_title("Why buck-boost")
    ax[0, 2].legend(fontsize=8)
    ax[0, 2].grid(alpha=0.3)

    # 4. cycle coverage vs window frames (Brief section 5)
    frames = np.arange(32, 320, 4)
    cov = [min(1.0, f * p.hop / p.fs_hz / p.cycle_len_s) * 100 for f in frames]
    ax[1, 0].plot(frames, cov)
    ax[1, 0].axvline(63, c="r", ls="--", lw=1, label="63 f (defect)")
    ax[1, 0].axvline(192, c="g", ls="--", lw=1, label="192 f (Rev A)")
    ax[1, 0].set_xlabel("analysis window  [frames]")
    ax[1, 0].set_ylabel(f"coverage of a {p.cycle_len_s:.2f} s cycle  [%]")
    ax[1, 0].set_title("Analysis-window coverage")
    ax[1, 0].legend()
    ax[1, 0].grid(alpha=0.3)

    # 5. I2C rise time vs pull-up for a few bus capacitances
    rps = np.linspace(500, 12000, 80)
    for cbus in (80, 150, 300, 400):
        tr = [I2C_TR_K * rp * cbus * 1e-12 * 1e9 for rp in rps]
        ax[1, 1].plot(rps / 1000, tr, label=f"{cbus} pF")
    ax[1, 1].axhline(1000, c="grey", lw=1, ls=":")
    ax[1, 1].axhline(300, c="r", lw=1, ls=":")
    ax[1, 1].text(11.6, 1030, "SM 1000 ns", ha="right", fontsize=7)
    ax[1, 1].text(11.6, 330, "FM 300 ns", ha="right", fontsize=7, c="r")
    ax[1, 1].axvline(p.i2c_rpu_ohm / 1000, ls="--", c="k", lw=0.8)
    ax[1, 1].set_xlabel("pull-up  [kOhm]")
    ax[1, 1].set_ylabel("rise time 0.3->0.7 Vdd  [ns]")
    ax[1, 1].set_title("I2C pull-up vs rise time")
    ax[1, 1].set_ylim(0, 2000)
    ax[1, 1].legend(fontsize=8)
    ax[1, 1].grid(alpha=0.3)

    # 6. memory budget bars
    mm = memory_budget(p)
    labels = ["internal\nSRAM used", "PSRAM\nused", "no-PSRAM\ntotal"]
    vals = [mm["internal_used_kb"], mm["psram_used_kb"], mm["without_psram_total_kb"]]
    caps_lim = [ESP32S3_SRAM_KB, ESP32S3_PSRAM_KB, ESP32S3_SRAM_KB]
    x = np.arange(3)
    ax[1, 2].bar(x - 0.18, vals, width=0.36, label="used")
    ax[1, 2].bar(x + 0.18, caps_lim, width=0.36, label="capacity")
    ax[1, 2].set_yscale("log")
    ax[1, 2].set_xticks(x)
    ax[1, 2].set_xticklabels(labels, fontsize=8)
    ax[1, 2].set_ylabel("kB (log)")
    ax[1, 2].set_title("Memory: PSRAM resolves Brief 8")
    ax[1, 2].legend(fontsize=8)
    ax[1, 2].grid(alpha=0.3, axis="y", which="both")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=110)
    print(f"plots written to {path}")
    return path


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="PulmoScan Rev A design simulation")
    ap.add_argument("--no-plot", action="store_true", help="skip matplotlib plots")
    args = ap.parse_args()

    p = Params()
    print(report(p))
    if not args.no_plot:
        make_plots(p)


if __name__ == "__main__":
    main()
