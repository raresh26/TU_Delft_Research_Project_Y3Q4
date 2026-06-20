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
# CONFIGURATION — CHANGE THESE PATHS
# ============================================================

# Your manually selected 16 clean/reverb pairs BEFORE preprocessing.
# This file contains clean_path, recorded_path, utterance_id, sex, speaker_playback, microphone.
SUBJECTIVE_RAW_CSV = "../../csv_files/rq3_subjective/rq3_subjective_reverb_16.csv"

# Your preprocessed reverberant audio TSV.
# This file is produced by preprocess_recorded_data_training.py and contains path_wav.
REVERB_PREPROCESSED_TSV = "../../csv_files/rq3_subjective/rq3_subjective_reverb_16_preprocessed.tsv"

# CHANGE THESE to your actual 4600-trained dictionary paths.
D_REVERB_PATH = "../../trained_kernels/Results_recorded_TIMIT_reverb_4800_samples/kernels_it27000.jld2"
D_CLEAN_PATH = "../../trained_kernels/Results_TIMIT_clean_full_training_personal/kernels_it27000.jld2"

# Outputs
OUTPUT_DIR = Path("../../csv_files/rq3_subjective")
OUTPUT_CLEAN_TSV = OUTPUT_DIR / "rq3_subjective_clean_16_generated.tsv"
OUTPUT_MANIFEST = OUTPUT_DIR / "rq3_subjective_manifest_16.csv"
OUTPUT_RESULTS_CSV = OUTPUT_DIR / "rq3_subjective_reconstruction_results_16_normal_mp_amp01.csv"

OUTPUT_AUDIO_DIR = Path("../../data_set/RQ3_subjective_reconstructions_16_normal_mp_amp01")

# Matching Pursuit settings
TARGET_FS = 16000
STOP_TYPE = "abs_amplitude"
STOP_CONDITION = 0.1
APPLY_NORMALIZATION = True

# Start with ROW_LIMIT = 1 to test. After the first row works, set ROW_LIMIT = None.
ROW_LIMIT = None

# For RQ3 subjective audio, this should be True.
SAVE_AUDIO = True

# Resume means completed rows are skipped if the result CSV already exists.
RESUME = True
OVERWRITE = False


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
    This function infers the stopping reason from the final activation.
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


def require_columns(df, required, name):
    missing = set(required) - set(df.columns)
    if missing:
        raise KeyError(f"{name} is missing required columns: {missing}")


# ============================================================
# MANIFEST CREATION
# ============================================================

def create_rq3_subjective_manifest(
    subjective_raw_csv,
    reverb_preprocessed_tsv,
    output_clean_tsv,
    output_manifest,
    d_clean_path,
    d_reverb_path,
):
    """
    Create the RQ3 subjective reconstruction manifest from the two files you have:

    1. rq3_subjective_reverb_16.csv
       Contains clean_path and metadata for the manually selected pairs.

    2. rq3_subjective_reverb_16_preprocessed.tsv
       Contains path_wav for the preprocessed reverberant recordings.

    Output manifest contains:
        clean input + D_clean
        clean input + D_reverb
        natural_reverb input + D_clean
        natural_reverb input + D_reverb
    """

    subjective_raw_csv = Path(subjective_raw_csv)
    reverb_preprocessed_tsv = Path(reverb_preprocessed_tsv)
    output_clean_tsv = Path(output_clean_tsv)
    output_manifest = Path(output_manifest)

    if not subjective_raw_csv.exists():
        raise FileNotFoundError(f"Missing subjective raw CSV: {subjective_raw_csv}")

    if not reverb_preprocessed_tsv.exists():
        raise FileNotFoundError(f"Missing reverb preprocessed TSV: {reverb_preprocessed_tsv}")

    raw = pd.read_csv(subjective_raw_csv)
    reverb = pd.read_csv(reverb_preprocessed_tsv, sep="\t")

    require_columns(
        raw,
        ["utterance_id", "clean_path", "recorded_path"],
        "Subjective raw CSV",
    )

    require_columns(
        reverb,
        ["utterance_id", "clean_path", "recorded_path", "path_wav"],
        "Reverb preprocessed TSV",
    )

    # --------------------------------------------------------
    # Generate the clean TSV automatically from the raw CSV
    # --------------------------------------------------------
    clean = raw[[
        "utterance_id",
        "sex",
        "original_split",
        "clean_path",
    ]].copy()

    clean = clean.rename(columns={"clean_path": "path_wav"})
    clean["input_condition"] = "clean"

    clean = clean.drop_duplicates("utterance_id").reset_index(drop=True)

    output_clean_tsv.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(output_clean_tsv, sep="\t", index=False)

    # --------------------------------------------------------
    # Build reconstruction manifest
    # --------------------------------------------------------
    rows = []

    def add_row(
        utterance_id,
        sex,
        input_condition,
        dictionary_name,
        dictionary_path,
        input_path,
        clean_reference_path,
        speaker_playback="",
        microphone="",
        source_recorded_path="",
    ):
        rows.append({
            "utterance_id": utterance_id,
            "sex": sex,
            "input_condition": input_condition,
            "dictionary_name": dictionary_name,
            "dictionary_path": dictionary_path,
            "input_path": input_path,
            "clean_reference_path": clean_reference_path,
            "speaker_playback": speaker_playback,
            "microphone": microphone,
            "source_recorded_path": source_recorded_path,
        })

    # Clean inputs reconstructed with both dictionaries
    for _, row in clean.iterrows():
        for dictionary_name, dictionary_path in [
            ("D_clean", d_clean_path),
            ("D_reverb", d_reverb_path),
        ]:
            add_row(
                utterance_id=row["utterance_id"],
                sex=row.get("sex", ""),
                input_condition="clean",
                dictionary_name=dictionary_name,
                dictionary_path=dictionary_path,
                input_path=row["path_wav"],
                clean_reference_path=row["path_wav"],
            )

    # Reverberant inputs reconstructed with both dictionaries
    for _, row in reverb.iterrows():
        for dictionary_name, dictionary_path in [
            ("D_clean", d_clean_path),
            ("D_reverb", d_reverb_path),
        ]:
            add_row(
                utterance_id=row["utterance_id"],
                sex=row.get("sex", ""),
                input_condition="natural_reverb",
                dictionary_name=dictionary_name,
                dictionary_path=dictionary_path,
                input_path=row["path_wav"],
                clean_reference_path=row["clean_path"],
                speaker_playback=row.get("speaker_playback", ""),
                microphone=row.get("microphone", ""),
                source_recorded_path=row.get("recorded_path", ""),
            )

    manifest = pd.DataFrame(rows)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_manifest, index=False)

    print("\nCreated RQ3 subjective clean TSV and manifest:")
    print("Clean TSV:", output_clean_tsv)
    print("Manifest:", output_manifest)
    print("\nClean rows:", len(clean))
    print("Preprocessed reverb rows:", len(reverb))
    print("Manifest rows:", len(manifest))

    print("\nManifest counts:")
    print(manifest.groupby(["input_condition", "dictionary_name"]).size())

    return manifest


# ============================================================
# RECONSTRUCTION RUNNER
# ============================================================

def run_reconstruction(
    manifest_csv,
    output_csv,
    output_audio_dir,
    save_audio=True,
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
        utterance_id_safe = safe_name(row.get("utterance_id", f"utt_{manifest_index}"))

        run_id = (
            f"{manifest_index:06d}_"
            f"{utterance_id_safe}_"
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

            # Matching Pursuit
            print("Starting matching_pursuit()...")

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

            # Metrics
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
                "utterance_id": row.get("utterance_id", ""),
                "sex": row.get("sex", ""),
                "input_condition": input_condition,
                "dictionary_name": dictionary_name,
                "dictionary_path": dictionary_path,
                "input_path": input_path,
                "clean_reference_path": row.get("clean_reference_path", ""),
                "speaker_playback": row.get("speaker_playback", ""),
                "microphone": row.get("microphone", ""),
                "source_recorded_path": row.get("source_recorded_path", ""),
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
                "utterance_id": row.get("utterance_id", ""),
                "sex": row.get("sex", ""),
                "input_condition": input_condition,
                "dictionary_name": dictionary_name,
                "dictionary_path": dictionary_path,
                "input_path": input_path,
                "clean_reference_path": row.get("clean_reference_path", ""),
                "speaker_playback": row.get("speaker_playback", ""),
                "microphone": row.get("microphone", ""),
                "source_recorded_path": row.get("source_recorded_path", ""),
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
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    create_rq3_subjective_manifest(
        subjective_raw_csv=SUBJECTIVE_RAW_CSV,
        reverb_preprocessed_tsv=REVERB_PREPROCESSED_TSV,
        output_clean_tsv=OUTPUT_CLEAN_TSV,
        output_manifest=OUTPUT_MANIFEST,
        d_clean_path=D_CLEAN_PATH,
        d_reverb_path=D_REVERB_PATH,
    )

    run_reconstruction(
        manifest_csv=OUTPUT_MANIFEST,
        output_csv=OUTPUT_RESULTS_CSV,
        output_audio_dir=OUTPUT_AUDIO_DIR,
        save_audio=SAVE_AUDIO,
        target_fs=TARGET_FS,
        stop_type=STOP_TYPE,
        stop_condition=STOP_CONDITION,
        apply_normalization=APPLY_NORMALIZATION,
        resume=RESUME,
        overwrite=OVERWRITE,
        row_limit=ROW_LIMIT,
    )


main()
