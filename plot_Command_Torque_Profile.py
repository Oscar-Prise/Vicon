"""Plot the commanded hip torque of one trial, overall and per gait cycle.

Run:  python plot_Command_Torque_Profile.py [path/to/<trial>_output_torque.csv]
      [--start ROW] [--end ROW] [--no-show]

Figures (saved next to the CSV):
  <trial>_mtr_cmd_plot.png       mtr_cmd_L/R over time, and the gait phase
  <trial>_gait_profile_plot.png  command vs gait cycle, mean +/- SD over strides

Gait cycle. Each stride runs from one heel strike to the next and is
time-normalized to 0-100 %. Heel strikes come from the gait phase main.py logs
(gc_L / gc_R, the value the torque was looked up with): the phase wraps from
~1 back to ~0 at every heel strike the Vicon PC detects. Normalizing by the real
heel-strike-to-heel-strike time (not plotting against gc itself) shows the
torque the leg actually received at each point of its stride, including
delay_factor and any timing error of the streamed phase.

CSVs recorded before main.py logged gc_* have no phase. For those, heel strikes
are reconstructed from the command itself: every extension peak is taken to sit
at the profile's peak %, so the plot reproduces the profile by construction and
cannot show delay_factor or timing errors.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from utils.utils_spline_slade_hip import DEFAULT_SPLINE_PARAMS, TNSRE_LG_SPLINE_PARAMS, spline_generator


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "data" / "test_run" / "AB01_1_scale_0.2_output_torque.csv"

STRIDE_TOL = 0.3  # keep strides within +/-30% of the median stride time

# Old CSVs only (no gc_*): profile the trial was recorded with, so the
# reconstructed heel strike lands in the right place. DEFAULT_SPLINE_PARAMS
# (Franks P1, ext peak at 10%) for trials from commit ce83cba on,
# TNSRE_LG_SPLINE_PARAMS (ext peak at 18%) before that.
PROFILE_PARAMS = DEFAULT_SPLINE_PARAMS
PEAK_GC = float(np.argmin(spline_generator(**PROFILE_PARAMS)))


def heel_strikes_from_gc(time, gc):
    """Heel-strike times from the logged phase (0-1, NaN = no mocap data).

    A heel strike is where the phase drops by more than half a stride between
    two valid samples. The wrap is seen one sample late, so the heel strike is
    placed gc_after_wrap * stride_time earlier.
    """
    valid = np.isfinite(gc)
    wraps = np.where(valid[1:] & valid[:-1] & (np.diff(gc) < -0.5))[0] + 1
    if len(wraps) < 2:
        return np.array([]), wraps
    median_T = np.median(np.diff(time[wraps]))
    return time[wraps] - gc[wraps] * median_T, wraps


def heel_strikes_from_peaks(time, cmd):
    """Old CSVs: heel strikes reconstructed from the command's extension peaks."""
    peaks, _ = find_peaks(-cmd, height=0.5 * np.max(-cmd), distance=30)
    t_pk = time[peaks]
    if len(t_pk) < 2:
        return np.array([])
    T = np.diff(t_pk)
    # Each peak sits at PEAK_GC % of its stride.
    return t_pk[1:] - PEAK_GC / 100.0 * T


def strides_between(time, cmd, heel_strikes, gc=None):
    """Command per stride, time-normalized to 0-100 %, on a 101-point grid.

    Skips strides of unusual length (pause, missed heel strike) and, when gc is
    given, strides with any sample lacking mocap data.
    """
    x = np.linspace(0, 100, 101)
    if len(heel_strikes) < 2:
        return np.empty((0, len(x)))
    median_T = np.median(np.diff(heel_strikes))
    strides = []
    for t0, t1 in zip(heel_strikes[:-1], heel_strikes[1:]):
        if abs((t1 - t0) - median_T) > STRIDE_TOL * median_T:
            continue
        mask = (time >= t0) & (time < t1)
        if mask.sum() < 20:
            continue
        if gc is not None and not np.all(np.isfinite(gc[mask])):
            continue
        strides.append(np.interp(x, 100.0 * (time[mask] - t0) / (t1 - t0), cmd[mask]))
    return np.array(strides).reshape(-1, len(x))


def label_directions(ax) -> None:
    """Mark heel strike and the flexion (+) / extension (-) torque directions."""
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.text(0.5, 0.02, "heel strike", transform=ax.get_xaxis_transform(),
            rotation=90, va="bottom", ha="left", color="gray")
    ax.text(1.01, 0.75, "Flexion (+) ↑", transform=ax.transAxes, rotation=90,
            va="center", ha="left", color="tab:green", fontweight="bold")
    ax.text(1.01, 0.25, "↓ Extension (−)", transform=ax.transAxes, rotation=90,
            va="center", ha="left", color="tab:red", fontweight="bold")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the commanded torque profile of a trial.")
    parser.add_argument("csv", nargs="?", default=str(DEFAULT_CSV), help="<trial>_output_torque.csv")
    parser.add_argument("--start", type=int, default=0, help="first row to use")
    parser.add_argument("--end", type=int, default=None, help="last row to use (default: all)")
    parser.add_argument("--no-show", action="store_true", help="save the figures without showing them")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    df = pd.read_csv(csv_path).iloc[args.start:args.end]
    time = df["time"].to_numpy()
    logged_gc = {"gc_L", "gc_R"} <= set(df.columns)
    if not logged_gc:
        print("No gc_L / gc_R in this CSV (recorded before main.py logged the phase): "
              f"reconstructing heel strikes from the extension peaks (peak at {PEAK_GC:.0f} %).")

    legs = {"L": ("mtr_cmd_L", "gc_L", "tab:blue"), "R": ("mtr_cmd_R", "gc_R", "tab:orange")}
    results = {}
    for leg, (cmd_col, gc_col, _) in legs.items():
        cmd = df[cmd_col].to_numpy()
        if logged_gc:
            gc = df[gc_col].to_numpy(dtype=float)
            hs, _ = heel_strikes_from_gc(time, gc)
            strides = strides_between(time, cmd, hs, gc)
        else:
            gc = None
            hs = heel_strikes_from_peaks(time, cmd)
            strides = strides_between(time, cmd, hs)
        results[leg] = (hs, gc, strides)
        print(f"{leg}: {len(hs)} heel strikes, {len(strides)} strides kept")

    # Figure 1: overall command (top) and gait phase (bottom)
    fig1, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for leg, (cmd_col, _, color) in legs.items():
        hs, gc, _ = results[leg]
        ax_top.plot(time, df[cmd_col], label=cmd_col, color=color, linewidth=1.5)
        if gc is not None:
            ax_bot.plot(time, 100.0 * gc, label=f"gc_{leg} (logged)", color=color, linewidth=1.2)
        ax_bot.plot(hs, np.zeros_like(hs), "v", color=color, markersize=5,
                    label=f"heel strike {leg}")
    ax_top.set_ylabel("motor command (Nm)")
    ax_top.set_title("mtr_cmd_L and mtr_cmd_R")
    ax_top.legend(loc="lower left")
    ax_bot.set_xlabel("time (s)")
    ax_bot.set_ylabel("gait phase (%)")
    ax_bot.set_ylim(-5, 105)
    ax_bot.legend(loc="upper right")
    fig1.tight_layout()

    # Figure 2: torque profile vs gait cycle, mean +/- SD
    fig2, ax = plt.subplots(figsize=(9, 5))
    x = np.linspace(0, 100, 101)
    for leg, (cmd_col, _, color) in legs.items():
        strides = results[leg][2]
        if len(strides) == 0:
            continue
        mean, std = strides.mean(axis=0), strides.std(axis=0)
        ax.plot(x, mean, color=color, linewidth=2, label=f"{cmd_col} mean (n={len(strides)})")
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.25)
    label_directions(ax)
    ax.set_xlabel("gait cycle (%), 0 = heel strike"
                  + ("" if logged_gc else "  [reconstructed from extension peaks]"))
    ax.set_ylabel("motor command (Nm)")
    ax.set_title("Torque profile vs gait cycle (mean ± SD)")
    ax.set_xlim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig2.tight_layout()

    stem = csv_path.with_suffix("")
    fig1.savefig(f"{stem}_mtr_cmd_plot.png", dpi=160)
    fig2.savefig(f"{stem}_gait_profile_plot.png", dpi=160)
    print(f"Saved {stem}_mtr_cmd_plot.png and {stem}_gait_profile_plot.png")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
