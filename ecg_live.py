#!/usr/bin/env python3
"""Real-time ECG viewer for Arduino + AD8232."""

import argparse
import sys
import time
from collections import deque

import numpy as np
import serial
import serial.tools.list_ports
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

FS = 500
ADC_MAX = (1 << 14) - 1
DISPLAY_SEC = 4
DISPLAY_LEN = FS * DISPLAY_SEC
REFRACT = int(0.25 * FS)


def build_filters():
    hp = butter(2, 0.5, btype="high", fs=FS, output="sos")
    b, a = iirnotch(60.0, 30.0, fs=FS)
    notch = tf2sos(b, a)
    lp = butter(4, 40.0, btype="low", fs=FS, output="sos")
    sos = np.vstack([hp, notch, lp])
    return sos, sosfilt_zi(sos)


def find_arduino():
    for p in serial.tools.list_ports.comports():
        if p.vid == 0x2341:
            return p.device
        if "arduino" in (p.description or "").lower():
            return p.device
        if "usbmodem" in p.device.lower():
            return p.device
    for p in serial.tools.list_ports.comports():
        if "bluetooth" not in p.device.lower() and "debug" not in p.device.lower():
            return p.device
    return None


def list_ports():
    ports = serial.tools.list_ports.comports()
    if not ports:
        print("No serial ports found.")
        return
    for p in ports:
        vid = f"{p.vid:04X}:{p.pid:04X}" if p.vid else "----:----"
        print(f"  {p.device:30s}  {vid}  {p.description}")


def main():
    ap = argparse.ArgumentParser(description="ECG live viewer")
    ap.add_argument("--port", help="Serial port (auto-detect if omitted)")
    ap.add_argument("--csv", metavar="FILE", help="Record to CSV file")
    ap.add_argument("--list", action="store_true", help="List serial ports and exit")
    args = ap.parse_args()

    if args.list:
        list_ports()
        return

    port = args.port or find_arduino()
    if not port:
        print("ERROR: Arduino not found. Use --port or --list.", file=sys.stderr)
        sys.exit(1)

    print(f"Opening {port} @ 115200 ...")
    ser = serial.Serial(port, 115200, timeout=0)
    time.sleep(2)
    ser.reset_input_buffer()

    deadline = time.time() + 3
    while time.time() < deadline:
        raw = ser.readline()
        if raw and raw.strip().startswith(b"#ECG"):
            print(f"Banner: {raw.decode(errors='ignore').strip()}")
            break

    # ---- filters ----
    sos, zi_template = build_filters()
    zi = None

    # ---- buffers ----
    filt_buf = deque([0.0] * DISPLAY_LEN, maxlen=DISPLAY_LEN)
    lo_buf = deque([0] * DISPLAY_LEN, maxlen=DISPLAY_LEN)
    read_buf = bytearray()

    # ---- R-wave state ----
    bpm = 0.0
    last_r_idx = -REFRACT
    r_times: deque[float] = deque(maxlen=10)
    peak_env = 0.0
    sample_n = 0

    # ---- CSV ----
    csv_f = None
    if args.csv:
        csv_f = open(args.csv, "w")
        csv_f.write("sample,adc,filtered,lead_off\n")

    # ---- plot ----
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.canvas.manager.set_window_title("ECG Live")

    xdata = np.arange(DISPLAY_LEN)
    (line_ecg,) = ax.plot(xdata, list(filt_buf), color="#00e676", linewidth=0.8)
    ax.set_xlim(0, DISPLAY_LEN)
    ax.set_ylim(-500, 500)
    ticks = np.arange(0, DISPLAY_LEN + 1, FS)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t / FS:.0f}s" for t in ticks])
    ax.set_ylabel("Filtered")
    ax.grid(True, color="#333333", linewidth=0.5)

    txt_bpm = ax.text(
        0.98, 0.95, "", transform=ax.transAxes,
        ha="right", va="top", fontsize=18, fontweight="bold", color="#ff1744",
    )
    txt_warn = ax.text(
        0.5, 0.5, "", transform=ax.transAxes,
        ha="center", va="center", fontsize=24, fontweight="bold",
        color="#ff9100", alpha=0.9,
    )
    fig.tight_layout()

    def update(_frame):
        nonlocal zi, bpm, last_r_idx, peak_env, sample_n, read_buf

        n = ser.in_waiting
        if n:
            read_buf.extend(ser.read(n))

        samples = []
        while b"\n" in read_buf:
            raw_line, read_buf = read_buf.split(b"\n", 1)
            text = raw_line.decode("ascii", errors="ignore").strip()
            if not text or text.startswith("#"):
                continue
            parts = text.split(",")
            if len(parts) != 2:
                continue
            try:
                samples.append((int(parts[0]), int(parts[1])))
            except ValueError:
                continue

        if not samples:
            return (line_ecg, txt_bpm, txt_warn)

        adc_arr = np.array([s[0] for s in samples], dtype=np.float64)
        centered = adc_arr - ADC_MAX / 2.0

        if zi is None:
            zi = zi_template * centered[0]
        filtered, zi = sosfilt(sos, centered, zi=zi)

        lead_off_recent = False
        for i, (adc_val, lo) in enumerate(samples):
            fv = filtered[i]
            filt_buf.append(fv)
            lo_buf.append(lo)
            if lo:
                lead_off_recent = True

            # R-wave: adaptive envelope threshold
            afv = abs(fv)
            peak_env = max(peak_env * 0.998, afv)
            thr = peak_env * 0.45
            if afv > thr and (sample_n - last_r_idx) > REFRACT and afv > 30:
                last_r_idx = sample_n
                r_times.append(time.time())
                if len(r_times) >= 3:
                    ivals = [r_times[j + 1] - r_times[j] for j in range(len(r_times) - 1)]
                    recent = ivals[-min(6, len(ivals)):]
                    avg = sum(recent) / len(recent)
                    if 0.2 < avg < 2.0:
                        bpm = 60.0 / avg

            if csv_f:
                csv_f.write(f"{sample_n},{adc_val},{fv:.2f},{lo}\n")
            sample_n += 1

        # redraw
        y = np.array(filt_buf)
        line_ecg.set_ydata(y)

        ymin, ymax = y.min(), y.max()
        margin = max((ymax - ymin) * 0.15, 50)
        ax.set_ylim(ymin - margin, ymax + margin)

        if lead_off_recent:
            line_ecg.set_color("#ff9100")
            txt_warn.set_text("LEAD OFF")
            txt_bpm.set_text("--- BPM")
        else:
            line_ecg.set_color("#00e676")
            txt_warn.set_text("")
            if bpm > 0:
                txt_bpm.set_text(f"{bpm:.0f} BPM")

        return (line_ecg, txt_bpm, txt_warn)

    _ani = FuncAnimation(fig, update, interval=30, blit=False, cache_frame_data=False)

    try:
        plt.show()
    finally:
        ser.close()
        if csv_f:
            csv_f.close()
            print(f"Saved {args.csv}  ({sample_n} samples)")
        print(f"Total samples: {sample_n}")


if __name__ == "__main__":
    main()
