from pathlib import Path
from math import gcd
import time

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly, correlate

# try:
from pystoi.stoi import stoi
# except ImportError as exc:
#     raise ImportError("Missing pystoi. Install with: pip install pystoi==0.4.1") from exc

#try:
from pesq import pesq
# except ImportError as exc:
#     raise ImportError("Missing pesq. Install with: pip install pesq==0.0.4") from exc


# ============================================================
# CONFIGURATION
# ============================================================

# Use your repaired 600-row merged reconstruction CSV.
RESULTS_CSV = Path("../../csv_files/rq3_objective/rq3_objective_reconstruction_results_100_fixed_650_kps_merged.csv")

OUTPUT_DIR = Path("../../csv_files/rq3_objective/results")
OUTPUT_METRICS_CSV = OUTPUT_DIR / "rq3_objective_metrics_100_fixed_650_kps.csv"
OUTPUT_SUMMARY_CSV = OUTPUT_DIR / "rq3_objective_metrics_summary_100_fixed_650_kps.csv"
OUTPUT_SUMMARY_COMPACT_CSV = OUTPUT_DIR / "rq3_objective_metrics_summary_compact_100_fixed_650_kps.csv"

TARGET_FS = 16000
NORMALIZE_FOR_METRICS = True
ALIGN_BEFORE_METRICS = True
MAX_ALIGNMENT_LAG_SEC = 0.5

# For a quick test, set UTTERANCE_LIMIT = 2. For the full run, set to None.
# For a temporary draft subset, set for example UTTERANCE_LIMIT = 50.
UTTERANCE_LIMIT = None

# If True, also compute STOI/PESQ for unreconstructed clean, natural, and artificial inputs.
# This is useful as a baseline against which reconstructions can be compared.
COMPUTE_INPUT_BASELINES = True

# Resume from an existing metric CSV.
RESUME = True
OVERWRITE = False


# ============================================================
# PATH HELPERS
# ============================================================

def normalize_path_string(path_value):
    return str(path_value).strip().strip('"').replace("\\", "/")


def resolve_existing_path(path_value):
    """
    Resolve paths robustly. This handles:
      - absolute Windows paths, e.g. C:/...
      - normal relative paths
      - paths saved as ../../data_set/... when script is run from project root
      - paths containing data_set/... or csv_files/...
    """
    raw = str(path_value).strip().strip('"')
    if raw == "" or raw.lower() == "nan":
        raise FileNotFoundError(f"Empty path: {path_value}")

    candidates = []

    p1 = Path(raw)
    p2 = Path(normalize_path_string(raw))
    candidates.extend([p1, p2])

    cwd = Path.cwd()
    script_dir = Path(__file__).resolve().parent
    candidates.extend([cwd / p1, cwd / p2, script_dir / p1, script_dir / p2])

    # If the path contains a project folder such as data_set or csv_files, try from cwd.
    parts = list(p2.parts)
    for marker in ["data_set", "csv_files", "trained_kernels"]:
        if marker in parts:
            idx = parts.index(marker)
            suffix = Path(*parts[idx:])
            candidates.extend([cwd / suffix, script_dir / suffix])

    # Remove duplicate candidates while preserving order.
    seen = set()
    unique_candidates = []
    for c in candidates:
        cs = str(c)
        if cs not in seen:
            seen.add(cs)
            unique_candidates.append(c)

    for c in unique_candidates:
        if c.exists():
            return c

    raise FileNotFoundError(
        "Could not resolve path:\n"
        f"  original: {path_value}\n"
        "Tried examples:\n  " + "\n  ".join(str(c) for c in unique_candidates[:8])
    )


# ============================================================
# AUDIO / METRIC HELPERS
# ============================================================

def load_audio_mono(path_value, target_fs=16000, normalize=True):
    path = resolve_existing_path(path_value)
    x, fs = sf.read(path, always_2d=True)
    x = x.astype(np.float64)
    x = np.mean(x, axis=1)

    if fs != target_fs:
        g = gcd(int(fs), int(target_fs))
        up = target_fs // g
        down = fs // g
        x = resample_poly(x, up, down).astype(np.float64)
        fs = target_fs

    x = x - np.mean(x)

    if normalize:
        peak = np.max(np.abs(x))
        if peak > 1e-10:
            x = x / peak

    return x.astype(np.float64), fs


def crop_or_pad(x, length):
    if len(x) >= length:
        return x[:length]
    return np.pad(x, (0, length - len(x)))


def align_degraded_to_reference(reference, degraded, fs, max_lag_sec=0.5):
    """
    Align degraded signal to reference using cross-correlation.
    Returns degraded_aligned, lag_samples.

    lag > 0 means degraded was delayed relative to reference and is cropped at the start.
    lag < 0 means degraded started earlier and is padded at the start.
    """
    reference = np.asarray(reference, dtype=np.float64)
    degraded = np.asarray(degraded, dtype=np.float64)

    if len(reference) == 0 or len(degraded) == 0:
        return crop_or_pad(degraded, len(reference)), 0

    # Use zero-mean versions for alignment.
    r = reference - np.mean(reference)
    d = degraded - np.mean(degraded)

    corr = correlate(d, r, mode="full", method="fft")
    lags = np.arange(-len(r) + 1, len(d))

    max_lag = int(round(max_lag_sec * fs))
    valid = np.abs(lags) <= max_lag

    if not np.any(valid):
        lag = 0
    else:
        valid_corr = corr[valid]
        valid_lags = lags[valid]
        lag = int(valid_lags[np.argmax(np.abs(valid_corr))])

    if lag > 0:
        aligned = degraded[lag:]
    elif lag < 0:
        aligned = np.pad(degraded, (-lag, 0))
    else:
        aligned = degraded

    aligned = crop_or_pad(aligned, len(reference))
    return aligned.astype(np.float64), lag


def compute_stoi_pesq(clean_reference_path, degraded_path):
    ref, fs_ref = load_audio_mono(clean_reference_path, TARGET_FS, normalize=NORMALIZE_FOR_METRICS)
    deg, fs_deg = load_audio_mono(degraded_path, TARGET_FS, normalize=NORMALIZE_FOR_METRICS)

    if fs_ref != TARGET_FS or fs_deg != TARGET_FS:
        raise ValueError(f"Unexpected sample rates: ref={fs_ref}, deg={fs_deg}")

    if ALIGN_BEFORE_METRICS:
        deg_metric, lag = align_degraded_to_reference(ref, deg, TARGET_FS, MAX_ALIGNMENT_LAG_SEC)
    else:
        deg_metric = crop_or_pad(deg, len(ref))
        lag = 0

    # Avoid exact zeros/NaNs.
    ref_metric = np.nan_to_num(ref.astype(np.float64))
    deg_metric = np.nan_to_num(deg_metric.astype(np.float64))

    # STOI expects same-length signals.
    stoi_score = float(stoi(ref_metric, deg_metric, TARGET_FS, extended=False))

    # PESQ at 16 kHz should use wideband mode.
    pesq_score = float(pesq(TARGET_FS, ref_metric, deg_metric, "wb"))

    return stoi_score, pesq_score, lag, len(ref_metric) / TARGET_FS


def compact_condition_name(input_condition, dictionary_name, is_baseline=False):
    if is_baseline:
        if input_condition == "clean":
            return "Clean input baseline"
        if input_condition == "natural_reverb":
            return "Natural reverb input baseline"
        if input_condition == "artificial_reverb":
            return "Artificial reverb input baseline"
        return f"{input_condition} input baseline"
    return f"{input_condition} + {dictionary_name}"


# ============================================================
# ROW BUILDERS
# ============================================================

def build_metric_rows_from_reconstructions(results):
    rows = []
    ok = results[results["status"] == "ok"].copy() if "status" in results.columns else results.copy()

    for _, row in ok.iterrows():
        rows.append({
            "metric_row_type": "reconstruction",
            "condition": compact_condition_name(row["input_condition"], row["dictionary_name"], is_baseline=False),
            "utterance_id": row.get("utterance_id", ""),
            "input_condition": row.get("input_condition", ""),
            "dictionary_name": row.get("dictionary_name", ""),
            "clean_reference_path": row.get("clean_reference_path", ""),
            "degraded_path": row.get("reconstruction_path", ""),
            "input_path": row.get("input_path", ""),
            "reconstruction_path": row.get("reconstruction_path", ""),
            "srr_db": row.get("srr_db", np.nan),
            "num_activations": row.get("num_activations", np.nan),
            "activations_per_second": row.get("activations_per_second", np.nan),
            "original_manifest_index": row.get("original_manifest_index", np.nan),
            "source_run_id": row.get("run_id", ""),
        })

    return pd.DataFrame(rows)


def build_metric_rows_from_input_baselines(results):
    """
    Build one baseline row per utterance and input_condition.
    These compare the unreconstructed input signal against the clean reference.
    """
    rows = []

    cols = ["utterance_id", "input_condition", "input_path", "clean_reference_path"]
    base = results[cols].drop_duplicates(["utterance_id", "input_condition"]).copy()

    for _, row in base.iterrows():
        rows.append({
            "metric_row_type": "input_baseline",
            "condition": compact_condition_name(row["input_condition"], "", is_baseline=True),
            "utterance_id": row.get("utterance_id", ""),
            "input_condition": row.get("input_condition", ""),
            "dictionary_name": "input_baseline",
            "clean_reference_path": row.get("clean_reference_path", ""),
            "degraded_path": row.get("input_path", ""),
            "input_path": row.get("input_path", ""),
            "reconstruction_path": "",
            "srr_db": np.nan,
            "num_activations": np.nan,
            "activations_per_second": np.nan,
            "original_manifest_index": np.nan,
            "source_run_id": "",
        })

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main():
    start_total = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if OVERWRITE and OUTPUT_METRICS_CSV.exists():
        OUTPUT_METRICS_CSV.unlink()

    results = pd.read_csv(RESULTS_CSV)

    if "status" in results.columns:
        results = results[results["status"] == "ok"].copy()

    if UTTERANCE_LIMIT is not None:
        selected_utts = sorted(results["utterance_id"].dropna().unique())[:UTTERANCE_LIMIT]
        results = results[results["utterance_id"].isin(selected_utts)].copy()
        print(f"UTTERANCE_LIMIT active: using {len(selected_utts)} utterances")

    recon_rows = build_metric_rows_from_reconstructions(results)

    if COMPUTE_INPUT_BASELINES:
        baseline_rows = build_metric_rows_from_input_baselines(results)
        all_rows = pd.concat([recon_rows, baseline_rows], ignore_index=True)
    else:
        all_rows = recon_rows

    print("Metric rows to compute:", len(all_rows))
    print(all_rows.groupby(["metric_row_type", "condition"]).size())

    done_keys = set()
    if RESUME and OUTPUT_METRICS_CSV.exists():
        existing = pd.read_csv(OUTPUT_METRICS_CSV)
        if "metric_key" in existing.columns:
            done_keys = set(existing[existing["status"] == "ok"]["metric_key"].astype(str))
        print("Resume enabled. Existing successful metric rows:", len(done_keys))

    for i, row in all_rows.iterrows():
        metric_key = f"{row['metric_row_type']}|{row['utterance_id']}|{row['input_condition']}|{row['dictionary_name']}"
        if metric_key in done_keys:
            continue

        print("\n" + "=" * 80)
        print(f"Metric row {i + 1}/{len(all_rows)}")
        print("Condition:", row["condition"])
        print("Utterance:", row["utterance_id"])

        t0 = time.time()
        try:
            stoi_score, pesq_score, lag_samples, metric_duration_sec = compute_stoi_pesq(
                row["clean_reference_path"],
                row["degraded_path"],
            )
            status = "ok"
            error = ""
        except Exception as exc:
            stoi_score = np.nan
            pesq_score = np.nan
            lag_samples = np.nan
            metric_duration_sec = np.nan
            status = "error"
            error = str(exc)
            print("[METRIC ERROR]", error)

        elapsed = time.time() - t0

        out = row.to_dict()
        out.update({
            "metric_key": metric_key,
            "stoi": stoi_score,
            "pesq_wb": pesq_score,
            "alignment_lag_samples": lag_samples,
            "alignment_lag_sec": lag_samples / TARGET_FS if pd.notna(lag_samples) else np.nan,
            "metric_duration_sec": metric_duration_sec,
            "target_fs": TARGET_FS,
            "normalize_for_metrics": NORMALIZE_FOR_METRICS,
            "align_before_metrics": ALIGN_BEFORE_METRICS,
            "elapsed_sec": elapsed,
            "status": status,
            "error": error,
        })

        out_df = pd.DataFrame([out])
        if OUTPUT_METRICS_CSV.exists():
            out_df.to_csv(OUTPUT_METRICS_CSV, mode="a", header=False, index=False)
        else:
            out_df.to_csv(OUTPUT_METRICS_CSV, index=False)

        print(f"STOI: {stoi_score:.4f}" if status == "ok" else "STOI: error")
        print(f"PESQ: {pesq_score:.4f}" if status == "ok" else "PESQ: error")
        print(f"Lag samples: {lag_samples}")
        print(f"Elapsed: {elapsed:.2f} s")

    metrics = pd.read_csv(OUTPUT_METRICS_CSV)
    ok = metrics[metrics["status"] == "ok"].copy()

    summary = (
        ok.groupby(["metric_row_type", "condition", "input_condition", "dictionary_name"])
        .agg(
            n=("stoi", "count"),
            srr_mean=("srr_db", "mean"),
            srr_std=("srr_db", "std"),
            stoi_mean=("stoi", "mean"),
            stoi_std=("stoi", "std"),
            pesq_mean=("pesq_wb", "mean"),
            pesq_std=("pesq_wb", "std"),
            activations_per_second_mean=("activations_per_second", "mean"),
            activations_per_second_std=("activations_per_second", "std"),
        )
        .reset_index()
    )
    summary.to_csv(OUTPUT_SUMMARY_CSV, index=False)

    compact = summary.copy()
    compact["SRR (dB)"] = compact.apply(
        lambda r: "--" if pd.isna(r["srr_mean"]) else f"{r['srr_mean']:.2f} ± {r['srr_std']:.2f}", axis=1
    )
    compact["STOI"] = compact.apply(lambda r: f"{r['stoi_mean']:.3f} ± {r['stoi_std']:.3f}", axis=1)
    compact["PESQ"] = compact.apply(lambda r: f"{r['pesq_mean']:.2f} ± {r['pesq_std']:.2f}", axis=1)
    compact = compact[["condition", "n", "SRR (dB)", "STOI", "PESQ"]]
    compact.to_csv(OUTPUT_SUMMARY_COMPACT_CSV, index=False)

    print("\nDone.")
    print("Saved metrics:", OUTPUT_METRICS_CSV)
    print("Saved summary:", OUTPUT_SUMMARY_CSV)
    print("Saved compact summary:", OUTPUT_SUMMARY_COMPACT_CSV)
    print("Total elapsed:", time.time() - start_total)
    print("\nCompact summary:")
    print(compact.to_string(index=False))



main()
