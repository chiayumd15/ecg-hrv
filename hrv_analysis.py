#!/usr/bin/env python3
"""HRV analysis & Poincaré plot from ECG CSV recorded by ecg_live.py."""

import argparse
import sys

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd

FS = 500


def load_ecg(path):
    df = pd.read_csv(path)
    for col in ("sample", "adc", "filtered", "lead_off"):
        if col not in df.columns:
            sys.exit(f"ERROR: missing column '{col}' in {path}")
    df = df[df["lead_off"] == 0].reset_index(drop=True)
    duration = len(df) / FS
    print(f"Loaded {len(df)} samples ({duration:.1f} s), lead-off rows removed")
    if duration < 60:
        print("WARNING: less than 1 minute of clean data — HRV results may be unreliable")
    return df


def detect_r_peaks(adc, fs=FS):
    signal = adc.values.astype(float)
    clean = nk.ecg_clean(signal, sampling_rate=fs, method="neurokit")
    _, info = nk.ecg_peaks(clean, sampling_rate=fs, method="neurokit")
    peaks = info["ECG_R_Peaks"]
    print(f"Detected {len(peaks)} R-peaks")
    return clean, peaks


def compute_hrv(peaks, fs=FS):
    time_hrv = nk.hrv_time(peaks, sampling_rate=fs)
    freq_hrv = nk.hrv_frequency(peaks, sampling_rate=fs, psd_method="welch")
    return time_hrv, freq_hrv


def poincare_plot(rr_ms, peaks, out_path):
    nonlinear_hrv = nk.hrv_nonlinear(peaks, sampling_rate=FS)
    rr1 = rr_ms[:-1]
    rr2 = rr_ms[1:]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(rr1, rr2, s=8, alpha=0.5, color="#1a73e8", edgecolors="none")
    ax.set_xlabel("RR(n) [ms]")
    ax.set_ylabel("RR(n+1) [ms]")
    ax.set_title("Poincaré Plot")
    lo = min(rr1.min(), rr2.min()) - 20
    hi = max(rr1.max(), rr2.max()) + 20
    ax.plot([lo, hi], [lo, hi], "k--", alpha=0.3, linewidth=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    sd1_val = nonlinear_hrv.get("HRV_SD1", [None])[0]
    sd2_val = nonlinear_hrv.get("HRV_SD2", [None])[0]
    if sd1_val is not None:
        ax.text(
            0.05, 0.95,
            f"SD1 = {sd1_val:.1f} ms\nSD2 = {sd2_val:.1f} ms",
            transform=ax.transAxes, va="top", fontsize=11,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Poincaré plot saved: {out_path}")
    return nonlinear_hrv


def ecg_strip_plot(clean, peaks, fs=FS, out_path="ecg_strip.png"):
    """Plot a 10-second strip of cleaned ECG with detected R-peaks."""
    n = min(len(clean), fs * 10)
    t = np.arange(n) / fs
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(t, clean[:n], color="#1a73e8", linewidth=0.7)
    strip_peaks = peaks[peaks < n]
    ax.scatter(strip_peaks / fs, clean[strip_peaks], color="#d32f2f", s=30, zorder=5, label="R-peak")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Amplitude")
    ax.set_title("ECG Strip (first 10 s)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"ECG strip saved: {out_path}")


def print_report(time_hrv, freq_hrv, nonlinear_hrv):
    print("\n" + "=" * 50)
    print("         HRV ANALYSIS REPORT")
    print("=" * 50)

    print("\n--- Time Domain ---")
    for key in ["HRV_RMSSD", "HRV_SDNN", "HRV_pNN50", "HRV_MeanNN", "HRV_CVNN"]:
        val = time_hrv.get(key, [None])[0]
        if val is not None:
            unit = "%" if "pNN" in key else "ms"
            print(f"  {key.replace('HRV_',''):10s}: {val:8.2f} {unit}")

    print("\n--- Frequency Domain ---")
    for key in ["HRV_LF", "HRV_HF", "HRV_LFHF"]:
        val = freq_hrv.get(key, [None])[0]
        if val is not None:
            unit = "ms²" if key != "HRV_LFHF" else ""
            print(f"  {key.replace('HRV_',''):10s}: {val:8.4f} {unit}")

    print("\n--- Nonlinear (Poincaré) ---")
    for key in ["HRV_SD1", "HRV_SD2", "HRV_SD1SD2"]:
        val = nonlinear_hrv.get(key, [None])[0]
        if val is not None:
            unit = "ms" if "SD1SD2" not in key else ""
            print(f"  {key.replace('HRV_',''):10s}: {val:8.2f} {unit}")

    print("=" * 50)


def main():
    ap = argparse.ArgumentParser(description="HRV analysis from ECG CSV")
    ap.add_argument("csv", help="ECG CSV file from ecg_live.py")
    ap.add_argument("--poincare", default="poincare.png", help="Poincaré plot output")
    ap.add_argument("--strip", default="ecg_strip.png", help="ECG strip output")
    args = ap.parse_args()

    df = load_ecg(args.csv)
    clean, peaks = detect_r_peaks(df["adc"])

    rr_raw = np.diff(peaks) / FS * 1000.0
    print(f"RR raw: {len(rr_raw)}, min={rr_raw.min():.0f} max={rr_raw.max():.0f} ms")

    # Artifact rejection: remove RR outside ±20% of local median (sliding window)
    rr = rr_raw.copy()
    mask = (rr > 300) & (rr < 2000)
    median_rr = np.median(rr[mask])
    mask &= (rr > median_rr * 0.75) & (rr < median_rr * 1.25)
    n_removed = len(rr) - mask.sum()
    rr = rr[mask]
    if n_removed:
        print(f"Removed {n_removed} artifact RR intervals (>{median_rr*1.25:.0f} or <{median_rr*0.75:.0f} ms)")

    # Rebuild clean peaks array for NeuroKit HRV functions
    good_idx = np.where(mask)[0]
    clean_peaks = peaks[np.concatenate([[0], good_idx + 1])]

    print(f"RR intervals: {len(rr)}, mean {rr.mean():.0f} ms, HR ~ {60000/rr.mean():.0f} bpm")

    time_hrv, freq_hrv = compute_hrv(clean_peaks)
    nonlinear_hrv = poincare_plot(rr, clean_peaks, args.poincare)
    ecg_strip_plot(clean, peaks, out_path=args.strip)
    print_report(time_hrv, freq_hrv, nonlinear_hrv)


if __name__ == "__main__":
    main()
