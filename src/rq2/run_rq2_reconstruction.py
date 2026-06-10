from pathlib import Path
from math import gcd
import time

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

# If this import fails, use: import setup_methods as sm
try:
    from rp_efficient_auditory_coding_reverberation.first_steps import setup_methods as sm
except ImportError:
    import setup_methods as sm


# ============================================================
# AUDIO HELPERS
# ============================================================

def load_audio_mono(
    path,
    target_fs=16000,
    apply_normalization=True,
):
    """
    Load audio, convert to mono, resample to target_fs,
    remove DC offset, and optionally peak-normalize.

    No bandpass filtering is applied.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Missing audio file: {path}")

    x, fs = sf.read(path, always_2d=True)
    x = x.astype(np.float64)

    # Convert to mono
    x = np.mean(x, axis=1)

    # Resample if needed
    if fs != target_fs:
        g = gcd(fs, target_fs)
        up = target_fs // g
        down = fs // g
        x = resample_poly(x, up, down).astype(np.float64)
        fs = target_fs

    # Remove DC offset
    x = x - np.mean(x)

    # Peak-normalize
    if apply_normalization:
        peak = np.max(np.abs(x))
        if peak > 1e-8:
            x = x / peak

    return x, fs


def compute_srr_db(x, residual, eps=1e-12):
    """
    Signal-to-residual ratio in dB.
    The signal is the MP input, and the residual is x - reconstruction.
    """
    signal_energy = np.sum(x ** 2)
    residual_energy = np.sum(residual ** 2)

    return 10.0 * np.log10((signal_energy + eps) / (residual_energy + eps))


def safe_name(text):
    """Make a safe filename component."""
    text = str(text)

    for ch in [":", "\\", "/", " ", "\t", "\n"]:
        text = text.replace(ch, "_")

    return text


def infer_stopped_by(encoded_audio, residual, stop_type, stop_condition):
    """
    The original matching_pursuit function does not explicitly return why it stopped.
    We infer it from the final activation and residual.
    """
    if len(encoded_audio) == 0:
        return "unknown"

    last_amp = encoded_audio[-1][1]

    if stop_type == "abs_amplitude":
        if abs(last_amp) < stop_condition:
            return "abs_amplitude"
        if np.linalg.norm(residual) < 1e-8:
            return "residual_norm"
        return "unknown"

    if stop_type == "iterations":
        return "iterations"

    return "unknown"


# ============================================================
# MAIN RQ2 RUNNER
# ============================================================

def run_rq2(
    manifest_csv,
    output_csv,
    output_audio_dir,
    save_audio=False,
    target_fs=16000,
    stop_type="abs_amplitude",
    stop_condition=0.1,
    apply_normalization=True,
    resume=True,
    overwrite=False,
    row_limit=None,
):
    manifest_csv = Path(manifest_csv)
    output_csv = Path(output_csv)
    output_audio_dir = Path(output_audio_dir)

    if not manifest_csv.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_csv}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_audio_dir.mkdir(parents=True, exist_ok=True)

    if overwrite and output_csv.exists():
        output_csv.unlink()
        print(f"Deleted old output CSV: {output_csv}")

    manifest = pd.read_csv(manifest_csv)

    required_cols = {
        "input_condition",
        "dictionary_name",
        "dictionary_path",
        "input_path",
    }

    missing = required_cols - set(manifest.columns)
    if missing:
        raise KeyError(f"Manifest is missing required columns: {missing}")

    if row_limit is not None:
        manifest = manifest.head(row_limit).copy()

    # Resume only successful rows
    done_run_ids = set()

    if resume and output_csv.exists():
        existing = pd.read_csv(output_csv)

        if "run_id" in existing.columns:
            if "status" in existing.columns:
                existing_ok = existing[existing["status"] == "ok"]
            else:
                existing_ok = existing

            done_run_ids = set(existing_ok["run_id"].astype(str))
            print(f"Resume enabled. Existing successful rows: {len(done_run_ids)}")

    # Load each dictionary only once
    dictionary_cache = {}

    for manifest_index, row in manifest.iterrows():
        input_condition = row["input_condition"]
        dictionary_name = row["dictionary_name"]
        dictionary_path = row["dictionary_path"]
        input_path = row["input_path"]

        input_stem = Path(str(input_path)).stem

        # If manifest was split across laptops, preserve original index
        original_index = row.get("original_manifest_index", manifest_index)

        run_id = (
            f"{int(original_index):06d}_"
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
            # Load dictionary if not already loaded
            if dictionary_path not in dictionary_cache:
                print(f"Loading dictionary: {dictionary_path}")
                dictionary_cache[dictionary_path] = sm.create_dictionary_from_JLD2(dictionary_path)

            dictionary = dictionary_cache[dictionary_path]

            # Load and preprocess input
            x, fs = load_audio_mono(
                input_path,
                target_fs=target_fs,
                apply_normalization=apply_normalization,
            )

            duration_sec = len(x) / fs

            # ====================================================
            # NORMAL MATCHING PURSUIT METHOD
            # ====================================================
            print("Starting normal matching_pursuit()...")

            encoded_audio, residual = sm.matching_pursuit(
                dictionary,
                x,
                stop_type=stop_type,
                stop_condition=stop_condition,
            )

            stopped_by = infer_stopped_by(
                encoded_audio=encoded_audio,
                residual=residual,
                stop_type=stop_type,
                stop_condition=stop_condition,
            )

            print("Finished matching_pursuit().")

            # Reconstruct
            reconstructed_audio = sm.reconstruct(
                dictionary,
                encoded_audio,
                output_length=len(x),
            )

            # Metrics for RQ2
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
                "fs": fs,
                "duration_sec": duration_sec,
                "num_activations": num_activations,
                "activations_per_second": activations_per_second,
                "srr_db": srr_db,
                "last_abs_amplitude": last_abs_amplitude,
                "stop_type": stop_type,
                "stop_condition": stop_condition,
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
                "fs": target_fs,
                "duration_sec": np.nan,
                "num_activations": np.nan,
                "activations_per_second": np.nan,
                "srr_db": np.nan,
                "last_abs_amplitude": np.nan,
                "stop_type": stop_type,
                "stop_condition": stop_condition,
                "apply_normalization": apply_normalization,
                "stopped_by": "",
                "elapsed_sec": np.nan,
                "reconstruction_path": "",
                "residual_path": "",
                "status": "error",
                "error": str(e),
            }

        # Save one row immediately, so progress is not lost
        new_df = pd.DataFrame([out_row])

        if output_csv.exists():
            new_df.to_csv(output_csv, mode="a", header=False, index=False)
        else:
            new_df.to_csv(output_csv, index=False)

    print("\nDone.")
    print(f"Saved results to: {output_csv}")


# ============================================================
# CONFIG-BASED MAIN
# ============================================================

def main(
    run_name="5",
    experiment_tag="normal_mp_amp01",
    save_audio=False,
    target_fs=16000,
    stop_type="abs_amplitude",
    stop_condition=0.1,
    apply_normalization=True,
    resume=True,
    overwrite=False,
    row_limit=1,
):
    """
    Change only these parameters.

    First test:
        run_name="5"
        row_limit=1

    Then mini test:
        run_name="5"
        row_limit=None

    Full run:
        run_name="100"
        row_limit=None
        save_audio=False
    """

    manifest_csv = f"../../csv_files/rq2_test/rq2_manifest_{run_name}.csv"
    output_csv = f"../../csv_files/rq2_results/rq2_sparsity_results_{run_name}_{experiment_tag}.csv"
    output_audio_dir = f"../../data_set/RQ2_reconstructions_{run_name}_{experiment_tag}"

    run_rq2(
        manifest_csv=manifest_csv,
        output_csv=output_csv,
        output_audio_dir=output_audio_dir,
        save_audio=save_audio,
        target_fs=target_fs,
        stop_type=stop_type,
        stop_condition=stop_condition,
        apply_normalization=apply_normalization,
        resume=resume,
        overwrite=overwrite,
        row_limit=row_limit,
    )


main(
    run_name="100_part1",
    experiment_tag="normal_mp_amp01_part1",
    save_audio=False,
    target_fs=16000,
    stop_type="abs_amplitude",
    stop_condition=0.1,
    apply_normalization=True,
    resume=True,
    overwrite=False,
    row_limit=None,
)