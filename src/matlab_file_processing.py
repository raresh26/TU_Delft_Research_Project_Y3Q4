# process_rir_mat_files.py

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

MAT_FILES = [
    "../matlab_files/MLS_channel1.mat",
    "../matlab_files/MLS_channel2.mat",
    "../matlab_files/TSP_channel1.mat",
    "../matlab_files/TSP_channel2.mat",
]

OUTPUT_CSV = "rir_room_metrics.csv"
OUTPUT_PLOT_DIR = Path("../plots/rir_plots")
OUTPUT_PLOT_DIR.mkdir(exist_ok=True)

# Use this when estimating direct-to-reverberant ratio.
# A short window around the direct sound is treated as direct sound.
DIRECT_WINDOW_MS = 2.5


# ============================================================
# BASIC FUNCTIONS
# ============================================================

def load_mat_rir(path):
    """
    Load RIR data from a MATLAB file.
    Expected variables:
        Fs
        RIR
        channelPlayback
        channelReceive
    """
    mat = sio.loadmat(path)

    fs = int(np.squeeze(mat["Fs"]))
    rir = np.asarray(mat["RIR"], dtype=float)
    playback_channel = int(np.squeeze(mat["channelPlayback"]))
    receive_channels = np.squeeze(mat["channelReceive"]).astype(int)

    return fs, rir, playback_channel, receive_channels


def schroeder_edc_db(h):
    """
    Compute Schroeder energy decay curve in dB.
    """
    h = np.asarray(h, dtype=float)

    # Remove a small DC offset estimated from the end of the signal
    tail_len = max(1, len(h) // 10)
    h = h - np.mean(h[-tail_len:])

    energy = h ** 2
    edc = np.cumsum(energy[::-1])[::-1]

    if np.max(edc) == 0:
        return np.full_like(edc, np.nan)

    edc_db = 10 * np.log10(edc / np.max(edc) + 1e-300)
    return edc_db


def fit_decay_time(edc_db, fs, upper_db, lower_db):
    """
    Fit a line to the decay curve between upper_db and lower_db.

    Examples:
        EDT: upper_db = 0,  lower_db = -10
        T20: upper_db = -5, lower_db = -25
        T30: upper_db = -5, lower_db = -35

    Returns:
        estimated RT60, slope, r2, number of fitted samples
    """
    t = np.arange(len(edc_db)) / fs

    mask = (edc_db <= upper_db) & (edc_db >= lower_db)

    if np.sum(mask) < 10:
        return np.nan, np.nan, np.nan, int(np.sum(mask))

    x = t[mask]
    y = edc_db[mask]

    slope, intercept = np.polyfit(x, y, 1)

    if slope >= 0:
        return np.nan, slope, np.nan, int(np.sum(mask))

    rt60 = -60.0 / slope

    y_pred = slope * x + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return rt60, slope, r2, int(np.sum(mask))


def estimate_reverb_times(h, fs):
    """
    Estimate EDT, T20, and T30 from an impulse response.

    The RIR is first cropped from the direct sound peak onward.
    """
    h = np.asarray(h, dtype=float)

    peak_sample = int(np.argmax(np.abs(h)))
    h_from_peak = h[peak_sample:]

    edc_db = schroeder_edc_db(h_from_peak)

    edt, _, r2_edt, n_edt = fit_decay_time(edc_db, fs, 0, -10)
    t20, _, r2_t20, n_t20 = fit_decay_time(edc_db, fs, -5, -25)
    t30, _, r2_t30, n_t30 = fit_decay_time(edc_db, fs, -5, -35)

    return {
        "peak_sample": peak_sample,
        "peak_time_s": peak_sample / fs,
        "EDT_s": edt,
        "T20_s": t20,
        "T30_s": t30,
        "r2_EDT": r2_edt,
        "r2_T20": r2_t20,
        "r2_T30": r2_t30,
        "n_EDT": n_edt,
        "n_T20": n_t20,
        "n_T30": n_t30,
        "edc_min_db": float(np.nanmin(edc_db)),
    }


def clarity_index(h, fs, split_ms):
    """
    Compute clarity index C50 or C80.

    C50 uses split_ms = 50.
    C80 uses split_ms = 80.

    C = 10 log10(early_energy / late_energy)
    """
    h = np.asarray(h, dtype=float)

    peak_sample = int(np.argmax(np.abs(h)))
    h = h[peak_sample:]

    split_sample = int(split_ms / 1000 * fs)

    early = np.sum(h[:split_sample] ** 2)
    late = np.sum(h[split_sample:] ** 2)

    return 10 * np.log10((early + 1e-300) / (late + 1e-300))


def direct_to_reverberant_ratio(h, fs, direct_window_ms=2.5):
    """
    Estimate direct-to-reverberant ratio using a small window around the direct peak.
    """
    h = np.asarray(h, dtype=float)

    peak_sample = int(np.argmax(np.abs(h)))

    half_window = int((direct_window_ms / 1000 * fs) / 2)

    start = max(0, peak_sample - half_window)
    end = min(len(h), peak_sample + half_window)

    direct_energy = np.sum(h[start:end] ** 2)
    reverb_energy = np.sum(h ** 2) - direct_energy

    return 10 * np.log10((direct_energy + 1e-300) / (reverb_energy + 1e-300))


def plot_rir_and_edc(h, fs, title, output_path):
    """
    Save a plot containing the RIR waveform and energy decay curve.
    """
    h = np.asarray(h, dtype=float)
    peak_sample = int(np.argmax(np.abs(h)))
    h_from_peak = h[peak_sample:]

    edc_db = schroeder_edc_db(h_from_peak)

    t_h = np.arange(len(h)) / fs
    t_edc = np.arange(len(edc_db)) / fs

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))

    axes[0].plot(t_h, h)
    axes[0].axvline(peak_sample / fs, linestyle="--")
    axes[0].set_title(title + " - RIR")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(t_edc, edc_db)
    axes[1].axhline(-5, linestyle="--")
    axes[1].axhline(-25, linestyle="--")
    axes[1].axhline(-35, linestyle="--")
    axes[1].set_title(title + " - Schroeder Energy Decay Curve")
    axes[1].set_xlabel("Time after direct sound (s)")
    axes[1].set_ylabel("Energy decay (dB)")
    axes[1].set_ylim(-80, 5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


# ============================================================
# MAIN SCRIPT
# ============================================================

def main():
    rows = []

    for mat_file in MAT_FILES:
        mat_path = Path(mat_file)

        if not mat_path.exists():
            print(f"[WARNING] File not found: {mat_path}")
            continue

        fs, rir_matrix, playback_channel, receive_channels = load_mat_rir(mat_path)

        method = mat_path.stem.split("_")[0]  # MLS or TSP

        print(f"Processing {mat_file}")
        print(f"  Fs = {fs}")
        print(f"  RIR shape = {rir_matrix.shape}")
        print(f"  Playback channel = {playback_channel}")
        print(f"  Receive channels = {receive_channels}")

        for mic_idx in range(rir_matrix.shape[1]):
            h = rir_matrix[:, mic_idx]
            receive_channel = int(receive_channels[mic_idx])

            metrics = estimate_reverb_times(h, fs)

            c50 = clarity_index(h, fs, split_ms=50)
            c80 = clarity_index(h, fs, split_ms=80)
            drr = direct_to_reverberant_ratio(
                h,
                fs,
                direct_window_ms=DIRECT_WINDOW_MS,
            )

            row = {
                "file": mat_file,
                "method": method,
                "fs": fs,
                "playback_channel": playback_channel,
                "mic_index": mic_idx + 1,
                "receive_channel": receive_channel,
                "C50_dB": c50,
                "C80_dB": c80,
                "DRR_dB": drr,
                **metrics,
            }

            rows.append(row)

            plot_name = (
                f"{method}_playback{playback_channel}_"
                f"mic{mic_idx + 1}_receive{receive_channel}.png"
            )

            plot_rir_and_edc(
                h,
                fs,
                title=f"{method}, speaker {playback_channel}, mic {mic_idx + 1}",
                output_path=OUTPUT_PLOT_DIR / plot_name,
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)

    # ============================================================
    # MLS vs TSP comparison
    # ============================================================

    comparison_metrics = ["EDT_s", "T20_s", "T30_s", "C50_dB", "C80_dB", "DRR_dB"]

    pivot = df.pivot_table(
        index=["playback_channel", "mic_index", "receive_channel"],
        columns="method",
        values=comparison_metrics
    )

    comparison_rows = []

    for idx in pivot.index:
        row = {
            "playback_channel": idx[0],
            "mic_index": idx[1],
            "receive_channel": idx[2],
        }

        for metric in comparison_metrics:
            try:
                mls_value = pivot.loc[idx, (metric, "MLS")]
                tsp_value = pivot.loc[idx, (metric, "TSP")]
                row[f"{metric}_MLS"] = mls_value
                row[f"{metric}_TSP"] = tsp_value
                row[f"{metric}_diff_TSP_minus_MLS"] = tsp_value - mls_value
            except KeyError:
                row[f"{metric}_MLS"] = np.nan
                row[f"{metric}_TSP"] = np.nan
                row[f"{metric}_diff_TSP_minus_MLS"] = np.nan

        comparison_rows.append(row)

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv("rir_mls_tsp_comparison.csv", index=False)

    print()
    print("MLS vs TSP comparison:")
    print(comparison_df.round(3))
    print()
    print("Mean absolute MLS/TSP differences:")
    diff_cols = [col for col in comparison_df.columns if "diff_TSP_minus_MLS" in col]
    print(comparison_df[diff_cols].abs().mean().round(3))


    print()
    print(f"Saved metrics to: {OUTPUT_CSV}")
    print(f"Saved plots to: {OUTPUT_PLOT_DIR}")

    print()
    print("Summary:")
    print(
        df[
            [
                "method",
                "playback_channel",
                "mic_index",
                "EDT_s",
                "T20_s",
                "T30_s",
                "r2_T20",
                "r2_T30",
                "C50_dB",
                "C80_dB",
                "DRR_dB",
            ]
        ].round(3)
    )

    print()
    print("Mean values by method:")
    print(
        df.groupby("method")[
            ["EDT_s", "T20_s", "T30_s", "C50_dB", "C80_dB", "DRR_dB"]
        ].mean().round(3)
    )


main()