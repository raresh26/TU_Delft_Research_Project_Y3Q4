from pathlib import Path
from math import gcd
import time

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

# If this import fails, run this script from a location where setup_methods.py is available,
# or change the import below to match your project structure.
try:
    from rp_efficient_auditory_coding_reverberation.first_steps import setup_methods as sm
except ImportError:
    import setup_methods as sm


# ============================================================
# CONFIGURATION
# ============================================================

# Use the fixed manifest with clean, natural_reverb, and artificial_reverb rows.
MANIFEST_CSV = Path("../../csv_files/rq3_objective/rq3_manifest_objective_100_with_artificial_part1.csv")

OUTPUT_RESULTS_CSV = Path("../../csv_files/rq3_objective/rq3_objective_reconstruction_results_100_fixed_650_kps_part1.csv")

OUTPUT_AUDIO_DIR = Path("../../data_set/RQ3_objective_reconstructions_100_fixed_650_kps_part1")

TARGET_FS = 16000
APPLY_NORMALIZATION = True
SAVE_AUDIO = True
RESUME = True
OVERWRITE = False

# Set ROW_LIMIT = 6 for a first test, then set ROW_LIMIT = None for the full 600-row run.
ROW_LIMIT = 6

# Fixed activation budget for fair comparison between dictionaries.
# For each input signal, K_i = round(TARGET_ACTIVATIONS_PER_SECOND * duration_sec).
TARGET_ACTIVATIONS_PER_SECOND = 650
STOP_TYPE = "iterations_per_second"
STOP_CONDITION = TARGET_ACTIVATIONS_PER_SECOND


# ============================================================
# HELPERS
# ============================================================

def safe_name(text):
    text = str(text)
    for ch in [":", "\\", "/", " ", "\t", "\n", "(", ")", "[", "]"]:
        text = text.replace(ch, "_")
    return text.replace(".WAV", "").replace(".wav", "")


def require_columns(df: pd.DataFrame, required, name: str):
    missing = set(required) - set(df.columns)
    if missing:
        raise KeyError(f"{name} is missing required columns: {missing}")


def check_file_exists(path_value, label):
    path = Path(str(path_value))
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


# ============================================================
# AUDIO HELPERS
# ============================================================

def load_audio_mono(path, target_fs=16000, apply_normalization=True):
    """
    Load audio, convert to mono, resample to target_fs,
    remove DC offset, and optionally peak-normalize.

    No filtering or loudness normalization is applied.
    """
    path = Path(str(path))

    if not path.exists():
        raise FileNotFoundError(f"Missing audio file: {path}")

    x, fs = sf.read(path, always_2d=True)
    x = x.astype(np.float64)

    # Convert to mono.
    x = np.mean(x, axis=1)

    # Resample if needed.
    if fs != target_fs:
        g = gcd(fs, target_fs)
        up = target_fs // g
        down = fs // g
        x = resample_poly(x, up, down).astype(np.float64)
        fs = target_fs

    # Remove DC offset.
    x = x - np.mean(x)

    # Peak-normalize for Matching Pursuit input consistency.
    if apply_normalization:
        peak = np.max(np.abs(x))
        if peak > 1e-8:
            x = x / peak

    return x, fs


def compute_srr_db(x, residual, eps=1e-12):
    """
    Signal-to-residual ratio in dB.
    Here the signal is the MP input and residual = input - reconstruction.
    """
    signal_energy = np.sum(x ** 2)
    residual_energy = np.sum(residual ** 2)
    return 10.0 * np.log10((signal_energy + eps) / (residual_energy + eps))


def infer_stopped_by(encoded_audio, residual, stop_type, stop_condition):
    if len(encoded_audio) == 0:
        return "unknown"

    if stop_type == "iterations":
        return "iterations"

    if stop_type == "abs_amplitude":
        last_amp = encoded_audio[-1][1]
        if abs(last_amp) < stop_condition:
            return "abs_amplitude"
        if np.linalg.norm(residual) < 1e-8:
            return "residual_norm"
        return "unknown"

    return "unknown"


def get_actual_stop_condition(stop_type, stop_condition, duration_sec):
    """
    Convert stop_type='iterations_per_second' to the format expected by matching_pursuit().
    """
    if stop_type == "iterations_per_second":
        actual_stop_type = "iterations"
        actual_stop_condition = max(1, int(round(float(stop_condition) * duration_sec)))
        target_activations_per_second = float(stop_condition)
    else:
        actual_stop_type = stop_type
        actual_stop_condition = stop_condition
        target_activations_per_second = ""

    return actual_stop_type, actual_stop_condition, target_activations_per_second


# ============================================================
# MANIFEST VALIDATION
# ============================================================

def load_and_validate_manifest(manifest_csv):
    manifest_csv = Path(manifest_csv)
    if not manifest_csv.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_csv}")

    manifest = pd.read_csv(manifest_csv)

    required_cols = {
        "utterance_id",
        "input_condition",
        "dictionary_name",
        "dictionary_path",
        "input_path",
        "clean_reference_path",
    }
    require_columns(manifest, required_cols, "Objective RQ3 manifest")

    if "original_manifest_index" not in manifest.columns:
        manifest["original_manifest_index"] = manifest.index

    print("\nLoaded manifest:", manifest_csv)
    print("Rows:", len(manifest))

    print("\nCounts by input condition and dictionary:")
    print(manifest.groupby(["input_condition", "dictionary_name"]).size())

    print("\nDictionary paths:")
    print(manifest[["dictionary_name", "dictionary_path"]].drop_duplicates())

    # Check dictionary files once.
    for _, row in manifest[["dictionary_name", "dictionary_path"]].drop_duplicates().iterrows():
        check_file_exists(row["dictionary_path"], f"dictionary for {row['dictionary_name']}")

    # Check audio paths for all rows. This avoids discovering missing files halfway through.
    missing_inputs = []
    missing_refs = []

    for _, row in manifest.iterrows():
        if not Path(str(row["input_path"])).exists():
            missing_inputs.append(row["input_path"])
        if not Path(str(row["clean_reference_path"])).exists():
            missing_refs.append(row["clean_reference_path"])

    if missing_inputs:
        print("\nFirst missing input paths:")
        print(missing_inputs[:10])
        raise FileNotFoundError(f"Found {len(missing_inputs)} missing input files.")

    if missing_refs:
        print("\nFirst missing clean_reference paths:")
        print(missing_refs[:10])
        raise FileNotFoundError(f"Found {len(missing_refs)} missing clean reference files.")

    return manifest


# ============================================================
# RECONSTRUCTION
# ============================================================

def run_reconstruction(
    manifest_csv,
    output_csv,
    output_audio_dir,
    save_audio=True,
    target_fs=16000,
    stop_type="iterations_per_second",
    stop_condition=650,
    apply_normalization=True,
    resume=True,
    overwrite=False,
    row_limit=None,
):
    output_csv = Path(output_csv)
    output_audio_dir = Path(output_audio_dir)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_audio_dir.mkdir(parents=True, exist_ok=True)

    if overwrite and output_csv.exists():
        output_csv.unlink()
        print(f"Deleted old output CSV: {output_csv}")

    manifest = load_and_validate_manifest(manifest_csv)

    if row_limit is not None:
        print(f"\nROW_LIMIT is active: running only first {row_limit} rows.")
        manifest = manifest.head(row_limit).copy()

    done_run_ids = set()

    if resume and output_csv.exists():
        existing = pd.read_csv(output_csv)
        if "run_id" in existing.columns:
            existing_ok = existing[existing["status"] == "ok"] if "status" in existing.columns else existing
            done_run_ids = set(existing_ok["run_id"].astype(str))
            print(f"\nResume enabled. Existing successful rows: {len(done_run_ids)}")

    dictionary_cache = {}

    for manifest_index, row in manifest.iterrows():
        input_condition = row["input_condition"]
        dictionary_name = row["dictionary_name"]
        dictionary_path = row["dictionary_path"]
        input_path = row["input_path"]

        input_stem = Path(str(input_path)).stem
        original_index = row.get("original_manifest_index", manifest_index)

        run_id = (
            f"{int(original_index):06d}_"
            f"{safe_name(row.get('utterance_id', 'unknown_utt'))}_"
            f"{safe_name(input_condition)}_"
            f"{safe_name(dictionary_name)}_"
            f"{safe_name(input_stem)}"
        )

        if run_id in done_run_ids:
            continue

        print("\n" + "=" * 80)
        print(f"Manifest row: {manifest_index + 1}/{len(manifest)}")
        print(f"Run ID: {run_id}")
        print(f"Input condition: {input_condition}")
        print(f"Dictionary: {dictionary_name}")
        print(f"Input: {input_path}")

        start_time = time.time()

        try:
            if dictionary_path not in dictionary_cache:
                print(f"Loading dictionary: {dictionary_path}")
                dictionary_cache[dictionary_path] = sm.create_dictionary_from_JLD2(dictionary_path)

            dictionary = dictionary_cache[dictionary_path]

            x, fs = load_audio_mono(
                input_path,
                target_fs=target_fs,
                apply_normalization=apply_normalization,
            )

            duration_sec = len(x) / fs

            actual_stop_type, actual_stop_condition, target_kps = get_actual_stop_condition(
                stop_type=stop_type,
                stop_condition=stop_condition,
                duration_sec=duration_sec,
            )

            print("Starting matching_pursuit()...")
            print(f"Stop type: {actual_stop_type}")
            print(f"Stop condition: {actual_stop_condition}")
            if target_kps != "":
                print(f"Target activations/s: {target_kps}")

            encoded_audio, residual = sm.matching_pursuit(
                dictionary,
                x,
                stop_type=actual_stop_type,
                stop_condition=actual_stop_condition,
            )

            stopped_by = infer_stopped_by(
                encoded_audio=encoded_audio,
                residual=residual,
                stop_type=actual_stop_type,
                stop_condition=actual_stop_condition,
            )

            reconstructed_audio = sm.reconstruct(
                dictionary,
                encoded_audio,
                output_length=len(x),
            )

            num_activations = len(encoded_audio)
            activations_per_second = num_activations / duration_sec
            srr_db = compute_srr_db(x, residual)
            last_abs_amplitude = abs(encoded_audio[-1][1]) if len(encoded_audio) > 0 else np.nan

            reconstruction_path = ""
            residual_path = ""

            if save_audio:
                condition_dir = output_audio_dir / f"{safe_name(input_condition)}_{safe_name(dictionary_name)}"
                condition_dir.mkdir(parents=True, exist_ok=True)

                reconstruction_path = condition_dir / f"{run_id}_reconstruction.wav"
                residual_path = condition_dir / f"{run_id}_residual.wav"

                sf.write(reconstruction_path, reconstructed_audio, fs, subtype="FLOAT")
                sf.write(residual_path, residual, fs, subtype="FLOAT")

                reconstruction_path = str(reconstruction_path)
                residual_path = str(residual_path)

            elapsed_sec = time.time() - start_time

            out_row = {
                "run_id": run_id,
                "manifest_index": manifest_index,
                "original_manifest_index": original_index,
                "utterance_id": row.get("utterance_id", ""),
                "input_condition": input_condition,
                "dictionary_name": dictionary_name,
                "dictionary_path": dictionary_path,
                "input_path": input_path,
                "clean_reference_path": row.get("clean_reference_path", ""),
                "speaker_playback": row.get("speaker_playback", ""),
                "microphone": row.get("microphone", ""),
                "rir_path": row.get("rir_path", ""),
                "target_rt60": row.get("target_rt60", ""),
                "measured_rt60": row.get("measured_rt60", ""),
                "fs": fs,
                "duration_sec": duration_sec,
                "num_activations": num_activations,
                "activations_per_second": activations_per_second,
                "srr_db": srr_db,
                "last_abs_amplitude": last_abs_amplitude,
                "requested_stop_type": stop_type,
                "requested_stop_condition": stop_condition,
                "stop_type": actual_stop_type,
                "stop_condition": actual_stop_condition,
                "target_activations_per_second": target_kps,
                "apply_normalization": apply_normalization,
                "stopped_by": stopped_by,
                "elapsed_sec": elapsed_sec,
                "reconstruction_path": reconstruction_path,
                "residual_path": residual_path,
                "status": "ok",
                "error": "",
            }

            print(f"Duration: {duration_sec:.3f} s")
            print(f"Activations: {num_activations}")
            print(f"Activations/s: {activations_per_second:.2f}")
            print(f"SRR: {srr_db:.2f} dB")
            print(f"Last abs amplitude: {last_abs_amplitude:.4f}")
            print(f"Stopped by: {stopped_by}")
            print(f"Elapsed: {elapsed_sec:.2f} s")

        except Exception as e:
            print(f"[ERROR] {e}")

            out_row = {
                "run_id": run_id,
                "manifest_index": manifest_index,
                "original_manifest_index": original_index,
                "utterance_id": row.get("utterance_id", ""),
                "input_condition": input_condition,
                "dictionary_name": dictionary_name,
                "dictionary_path": dictionary_path,
                "input_path": input_path,
                "clean_reference_path": row.get("clean_reference_path", ""),
                "speaker_playback": row.get("speaker_playback", ""),
                "microphone": row.get("microphone", ""),
                "rir_path": row.get("rir_path", ""),
                "target_rt60": row.get("target_rt60", ""),
                "measured_rt60": row.get("measured_rt60", ""),
                "fs": target_fs,
                "duration_sec": np.nan,
                "num_activations": np.nan,
                "activations_per_second": np.nan,
                "srr_db": np.nan,
                "last_abs_amplitude": np.nan,
                "requested_stop_type": stop_type,
                "requested_stop_condition": stop_condition,
                "stop_type": "",
                "stop_condition": "",
                "target_activations_per_second": "",
                "apply_normalization": apply_normalization,
                "stopped_by": "",
                "elapsed_sec": np.nan,
                "reconstruction_path": "",
                "residual_path": "",
                "status": "error",
                "error": str(e),
            }

        new_df = pd.DataFrame([out_row])

        if output_csv.exists():
            new_df.to_csv(output_csv, mode="a", header=False, index=False)
        else:
            new_df.to_csv(output_csv, index=False)

    print("\nDone.")
    print(f"Saved results to: {output_csv}")


def main():
    run_reconstruction(
        manifest_csv=MANIFEST_CSV,
        output_csv=OUTPUT_RESULTS_CSV,
        output_audio_dir=OUTPUT_AUDIO_DIR,
        save_audio=SAVE_AUDIO,
        target_fs=TARGET_FS,
        stop_type=STOP_TYPE,
        stop_condition=STOP_CONDITION,
        apply_normalization=APPLY_NORMALIZATION,
        resume=RESUME,
        overwrite=OVERWRITE,
        row_limit=None,
    )


main()
