from pathlib import Path
import argparse
import json
from math import gcd

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import correlate, correlation_lags, resample_poly

# What the script does

# For every row in your metadata CSV, it does this:

# Reads the clean TIMIT file from clean_path.
# Reads the naturally reverberant recording from recorded_path.
# Converts audio to mono
# Resamples audio to 16 kHz
# Detects where speech starts and ends in the clean signal.
# Aligns the clean and recorded signals using cross-correlation.
# Crops the recorded signal to keep only:
# speech start - 0.1 seconds
# to
# speech end + 0.7 seconds

# So it keeps a short reverberation tail but removes most of the useless noise at the end.

# Removes DC offset
# This removes any constant vertical shift in the waveform.
# Peak-normalizes the signal
# This scales the signal so the maximum amplitude is 1.
# Saves the processed .wav files into your output folder.
# Creates a .tsv file for Julia training.
# This file contains a column called path_wav, which points to the processed audio files.

# ============================================================
# CONFIGURATION — CHANGE THESE
# ============================================================



METADATA_CSV = "../../csv_files/rq3_subjective/rq3_subjective_reverb_16.csv"
OUTPUT_DIR = "../../data_set/RQ3_subjective_natural_reverb_16_preprocessed"
OUTPUT_TSV = "../../csv_files/rq3_subjective/rq3_subjective_reverb_16_preprocessed.tsv"

TARGET_FS = 16000
PRE_MARGIN_SEC = 0.10
TAIL_SEC = 0.70


def load_audio(path: str, target_fs: int = TARGET_FS):
    """Load audio, convert to mono, and resample if needed."""
    audio, fs = sf.read(path, always_2d=True)
    audio = audio.astype(np.float32)

    # Convert to mono if needed
    audio = np.mean(audio, axis=1)

    if fs != target_fs:
        g = gcd(fs, target_fs)
        up = target_fs // g
        down = fs // g
        audio = resample_poly(audio, up, down).astype(np.float32)
        fs = target_fs

    return audio, fs


def remove_dc(x: np.ndarray):
    """Remove DC offset."""
    return x - np.mean(x)


def peak_normalize(x: np.ndarray, eps: float = 1e-8):
    """Peak-normalize signal to max absolute value 1."""
    peak = np.max(np.abs(x))

    if peak < eps:
        return x

    return x / peak


def detect_speech_region(
    clean: np.ndarray,
    fs: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    threshold_ratio: float = 0.03,
):
    """
    Detect active speech region from the clean signal using short-time RMS energy.
    Returns speech_start and speech_end in samples.
    """

    clean = remove_dc(clean)

    frame_len = int(frame_ms / 1000 * fs)
    hop_len = int(hop_ms / 1000 * fs)

    if len(clean) < frame_len:
        return 0, len(clean)

    rms_values = []
    frame_starts = []

    for start in range(0, len(clean) - frame_len + 1, hop_len):
        frame = clean[start:start + frame_len]
        rms = np.sqrt(np.mean(frame ** 2))
        rms_values.append(rms)
        frame_starts.append(start)

    rms_values = np.array(rms_values)
    frame_starts = np.array(frame_starts)

    max_rms = np.max(rms_values)

    if max_rms <= 1e-8:
        return 0, len(clean)

    threshold = threshold_ratio * max_rms
    active_frames = np.where(rms_values > threshold)[0]

    if len(active_frames) == 0:
        return 0, len(clean)

    first_frame = active_frames[0]
    last_frame = active_frames[-1]

    speech_start = frame_starts[first_frame]
    speech_end = frame_starts[last_frame] + frame_len

    speech_start = max(0, speech_start)
    speech_end = min(len(clean), speech_end)

    return speech_start, speech_end


def estimate_delay(clean_active: np.ndarray, recorded: np.ndarray):
    """
    Estimate delay between clean active speech and recorded signal using cross-correlation.

    Returns lag in samples. A positive lag means the clean signal starts around
    that sample index in the recorded signal.
    """

    clean_active = peak_normalize(remove_dc(clean_active))
    recorded = peak_normalize(remove_dc(recorded))

    corr = correlate(recorded, clean_active, mode="full", method="fft")
    lags = correlation_lags(len(recorded), len(clean_active), mode="full")

    best_lag = lags[np.argmax(np.abs(corr))]

    return int(best_lag)


def crop_recorded_signal(
    clean: np.ndarray,
    recorded: np.ndarray,
    fs: int,
    pre_margin_sec: float = 0.10,
    tail_sec: float = 0.70,
):
    """
    Crop recorded reverberant signal to:
    speech_start - pre_margin_sec -> speech_end + tail_sec

    Speech start/end are detected from the clean signal.
    Alignment is estimated using cross-correlation.
    """

    speech_start, speech_end = detect_speech_region(clean, fs)
    clean_active = clean[speech_start:speech_end]

    delay = estimate_delay(clean_active, recorded)

    pre_margin = int(pre_margin_sec * fs)
    tail = int(tail_sec * fs)

    recorded_start = delay - pre_margin
    recorded_end = delay + len(clean_active) + tail

    recorded_start = max(0, recorded_start)
    recorded_end = min(len(recorded), recorded_end)

    segment = recorded[recorded_start:recorded_end]

    segment = remove_dc(segment)
    segment = peak_normalize(segment)

    info = {
        "clean_speech_start": int(speech_start),
        "clean_speech_end": int(speech_end),
        "estimated_delay_samples": int(delay),
        "recorded_crop_start": int(recorded_start),
        "recorded_crop_end": int(recorded_end),
        "segment_length_samples": int(len(segment)),
        "segment_duration_sec": float(len(segment) / fs),
    }

    return segment, info


def safe_filename_from_row(row, index: int):
    """
    Create a safe output filename using metadata if available.
    """

    clean_stem = Path(row["clean_path"]).stem
    recorded_stem = Path(row["recorded_path"]).stem

    speaker = row.get("speaker_playback", "speaker")
    microphone = row.get("microphone", "mic")
    split = row.get("original_split", "split")

    filename = f"{index:06d}_{split}_{speaker}_{microphone}_{recorded_stem}_{clean_stem}.wav"

    # Keep filename safe on Windows
    filename = filename.replace(":", "_").replace("\\", "_").replace("/", "_")

    return filename


def preprocess_metadata(
    metadata_csv: str,
    output_dir: str,
    output_tsv: str,
    target_fs: int = TARGET_FS,
    pre_margin_sec: float = 0.10,
    tail_sec: float = 0.70,
):
    """
    Input CSV must contain:
        clean_path
        recorded_path

    Output TSV contains:
        path_wav

    This TSV can be used by kernel_learning.jl with:
        --tsv_col_path path_wav
    """

    metadata = pd.read_csv(metadata_csv)

    required_columns = {"clean_path", "recorded_path"}
    missing = required_columns - set(metadata.columns)

    if missing:
        raise KeyError(f"Missing required columns in metadata CSV: {missing}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for index, row in metadata.iterrows():
        clean_path = row["clean_path"]
        recorded_path = row["recorded_path"]

        if not Path(clean_path).exists():
            print(f"[WARNING] Missing clean file: {clean_path}")
            continue

        if not Path(recorded_path).exists():
            print(f"[WARNING] Missing recorded file: {recorded_path}")
            continue

        clean, fs_clean = load_audio(clean_path, target_fs)
        recorded, fs_recorded = load_audio(recorded_path, target_fs)

        if fs_clean != target_fs or fs_recorded != target_fs:
            raise RuntimeError("Unexpected sampling rate after resampling.")

        segment, info = crop_recorded_signal(
            clean=clean,
            recorded=recorded,
            fs=target_fs,
            pre_margin_sec=pre_margin_sec,
            tail_sec=tail_sec,
        )

        if len(segment) == 0:
            print(f"[WARNING] Empty segment for: {recorded_path}")
            continue

        output_filename = safe_filename_from_row(row, index)
        output_path = output_dir / output_filename

        sf.write(output_path, segment, target_fs, subtype="FLOAT")

        output_row = row.to_dict()
        output_row["path_wav"] = str(output_path)
        output_row["fs"] = target_fs
        output_row["duration_sec"] = len(segment) / target_fs

        # Useful if you want to use --tsv_col_segments
        output_row["segments"] = json.dumps([{
            "start": 0,
            "end": int(len(segment))
        }])

        output_row.update(info)

        rows.append(output_row)

    output_df = pd.DataFrame(rows)
    output_tsv = Path(output_tsv)
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_tsv, sep="\t", index=False)

    print(f"Saved processed audio to: {output_dir}")
    print(f"Saved training TSV to: {output_tsv}")
    print(f"Number of processed files: {len(output_df)}")


def main():
    preprocess_metadata(
        metadata_csv=METADATA_CSV,
        output_dir=OUTPUT_DIR,
        output_tsv=OUTPUT_TSV,
        target_fs=TARGET_FS,
        pre_margin_sec=PRE_MARGIN_SEC,
        tail_sec=TAIL_SEC,
    )

    df = pd.read_csv(OUTPUT_TSV, sep="\t")

    print("\nCheck output TSV:")
    print("Number of processed files:", len(df))
    print("\nPath existence:")
    print(df["path_wav"].map(lambda p: Path(p).exists()).value_counts())
    print("\nDuration statistics:")
    print(df["duration_sec"].describe())
    print("\nExample rows:")
    print(df[["clean_path", "recorded_path", "path_wav", "duration_sec"]].head())


main()