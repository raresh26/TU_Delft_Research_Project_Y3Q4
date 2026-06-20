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

SUBJECTIVE_RAW_CSV = "../../csv_files/rq3_subjective/rq3_subjective_reverb_16.csv"
REVERB_PREPROCESSED_TSV = "../../csv_files/rq3_subjective/rq3_subjective_reverb_16_preprocessed.tsv"

# CHANGE THESE to your actual 4600-trained .jld2 dictionary paths.
D_REVERB_PATH = "../../trained_kernels/Results_recorded_TIMIT_reverb_4800_samples/kernels_it27000.jld2"
D_CLEAN_PATH = "../../trained_kernels/Results_TIMIT_clean_full_training_personal/kernels_it27000.jld2"

OUTPUT_DIR = Path("../../csv_files/rq3_subjective")
GENERATED_CLEAN_TSV = OUTPUT_DIR / "rq3_subjective_clean_16_generated.tsv"
GENERATED_MANIFEST_CSV = OUTPUT_DIR / "rq3_subjective_manifest_16_fixed_650_kps.csv"

EXPERIMENT_TAG = "fixed_650_kps"
OUTPUT_RESULTS_CSV = OUTPUT_DIR / f"rq3_subjective_reconstruction_results_16_{EXPERIMENT_TAG}.csv"
OUTPUT_AUDIO_DIR = Path(f"../../data_set/RQ3_subjective_reconstructions_16_{EXPERIMENT_TAG}")

TARGET_FS = 16000
APPLY_NORMALIZATION = True
SAVE_AUDIO = True
RESUME = True
OVERWRITE = False
ROW_LIMIT = None  # Set to 1 for a first test, then None for the full run.

TARGET_ACTIVATIONS_PER_SECOND = 650
STOP_TYPE = "iterations_per_second"
STOP_CONDITION = TARGET_ACTIVATIONS_PER_SECOND


# ============================================================
# HELPERS
# ============================================================

def normalize_path_string(path: str) -> str:
    return str(path).replace("\\", "/").strip().strip('"')


def extract_timit_id(path: str) -> str:
    p = normalize_path_string(path)
    p_upper = p.upper()

    for split in ["/TEST/", "/TRAIN/"]:
        idx = p_upper.find(split)
        if idx != -1:
            return p_upper[idx + 1:]

    for split in ["TEST/", "TRAIN/"]:
        idx = p_upper.find(split)
        if idx != -1:
            return p_upper[idx:]

    raise ValueError(f"Could not extract TIMIT ID from path: {path}")


def require_columns(df: pd.DataFrame, required, name: str):
    missing = set(required) - set(df.columns)
    if missing:
        raise KeyError(f"{name} is missing required columns: {missing}")


def safe_name(text):
    text = str(text)
    for ch in [":", "\\", "/", " ", "\t", "\n"]:
        text = text.replace(ch, "_")
    return text


# ============================================================
# AUDIO HELPERS
# ============================================================

def load_audio_mono(path, target_fs=16000, apply_normalization=True):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Missing audio file: {path}")

    x, fs = sf.read(path, always_2d=True)
    x = x.astype(np.float64)
    x = np.mean(x, axis=1)

    if fs != target_fs:
        g = gcd(fs, target_fs)
        up = target_fs // g
        down = fs // g
        x = resample_poly(x, up, down).astype(np.float64)
        fs = target_fs

    x = x - np.mean(x)

    if apply_normalization:
        peak = np.max(np.abs(x))
        if peak > 1e-8:
            x = x / peak

    return x, fs


def compute_srr_db(x, residual, eps=1e-12):
    signal_energy = np.sum(x ** 2)
    residual_energy = np.sum(residual ** 2)
    return 10.0 * np.log10((signal_energy + eps) / (residual_energy + eps))


def infer_stopped_by(encoded_audio, residual, stop_type, stop_condition):
    if len(encoded_audio) == 0:
        return "unknown"

    if stop_type == "iterations":
        return "iterations"

    last_amp = encoded_audio[-1][1]

    if stop_type == "abs_amplitude":
        if abs(last_amp) < stop_condition:
            return "abs_amplitude"
        if np.linalg.norm(residual) < 1e-8:
            return "residual_norm"
        return "unknown"

    return "unknown"


def get_actual_stop_condition(stop_type, stop_condition, duration_sec):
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
# MANIFEST CREATION
# ============================================================

def build_rq3_subjective_manifest(
    subjective_raw_csv,
    reverb_preprocessed_tsv,
    d_clean_path,
    d_reverb_path,
    generated_clean_tsv,
    generated_manifest_csv,
):
    raw = pd.read_csv(subjective_raw_csv)
    reverb = pd.read_csv(reverb_preprocessed_tsv, sep="\t")

    require_columns(raw, ["clean_path", "recorded_path"], "Raw subjective CSV")
    require_columns(reverb, ["clean_path", "path_wav"], "Preprocessed reverb TSV")

    if "utterance_id" not in raw.columns:
        raw["utterance_id"] = raw["clean_path"].map(extract_timit_id)

    if "utterance_id" not in reverb.columns:
        reverb["utterance_id"] = reverb["clean_path"].map(extract_timit_id)

    raw["utterance_id"] = raw["utterance_id"].astype(str).str.upper()
    reverb["utterance_id"] = reverb["utterance_id"].astype(str).str.upper()

    clean = raw[["utterance_id", "clean_path"]].drop_duplicates("utterance_id").copy()
    clean = clean.rename(columns={"clean_path": "path_wav"})
    clean["input_condition"] = "clean"
    clean = clean.sort_values("utterance_id").reset_index(drop=True)

    generated_clean_tsv.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(generated_clean_tsv, sep="\t", index=False)

    if "speaker_playback" not in reverb.columns:
        reverb["speaker_playback"] = ""
    if "microphone" not in reverb.columns:
        reverb["microphone"] = ""

    rows = []

    for _, row in clean.iterrows():
        for dictionary_name, dictionary_path in [
            ("D_clean", d_clean_path),
            ("D_reverb", d_reverb_path),
        ]:
            rows.append({
                "utterance_id": row["utterance_id"],
                "input_condition": "clean",
                "dictionary_name": dictionary_name,
                "dictionary_path": dictionary_path,
                "input_path": row["path_wav"],
                "clean_reference_path": row["path_wav"],
                "speaker_playback": "",
                "microphone": "",
            })

    for _, row in reverb.iterrows():
        for dictionary_name, dictionary_path in [
            ("D_clean", d_clean_path),
            ("D_reverb", d_reverb_path),
        ]:
            rows.append({
                "utterance_id": row["utterance_id"],
                "input_condition": "natural_reverb",
                "dictionary_name": dictionary_name,
                "dictionary_path": dictionary_path,
                "input_path": row["path_wav"],
                "clean_reference_path": row.get("clean_path", ""),
                "speaker_playback": row.get("speaker_playback", ""),
                "microphone": row.get("microphone", ""),
            })

    manifest = pd.DataFrame(rows).reset_index(drop=True)
    manifest["original_manifest_index"] = manifest.index

    generated_manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(generated_manifest_csv, index=False)

    print("Generated clean TSV:", generated_clean_tsv)
    print("Generated manifest:", generated_manifest_csv)
    print("Clean rows:", len(clean))
    print("Preprocessed reverb rows:", len(reverb))
    print("Manifest rows:", len(manifest))
    print("\nManifest counts:")
    print(manifest.groupby(["input_condition", "dictionary_name"]).size())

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
    manifest_csv = Path(manifest_csv)
    output_csv = Path(output_csv)
    output_audio_dir = Path(output_audio_dir)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_audio_dir.mkdir(parents=True, exist_ok=True)

    if overwrite and output_csv.exists():
        output_csv.unlink()
        print(f"Deleted old output CSV: {output_csv}")

    manifest = pd.read_csv(manifest_csv)

    required_cols = {"input_condition", "dictionary_name", "dictionary_path", "input_path"}
    missing = required_cols - set(manifest.columns)
    if missing:
        raise KeyError(f"Manifest is missing required columns: {missing}")

    if row_limit is not None:
        manifest = manifest.head(row_limit).copy()

    done_run_ids = set()

    if resume and output_csv.exists():
        existing = pd.read_csv(output_csv)
        if "run_id" in existing.columns:
            existing_ok = existing[existing["status"] == "ok"] if "status" in existing.columns else existing
            done_run_ids = set(existing_ok["run_id"].astype(str))
            print(f"Resume enabled. Existing successful rows: {len(done_run_ids)}")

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


# ============================================================
# MAIN
# ============================================================

def main():
    build_rq3_subjective_manifest(
        subjective_raw_csv=SUBJECTIVE_RAW_CSV,
        reverb_preprocessed_tsv=REVERB_PREPROCESSED_TSV,
        d_clean_path=D_CLEAN_PATH,
        d_reverb_path=D_REVERB_PATH,
        generated_clean_tsv=GENERATED_CLEAN_TSV,
        generated_manifest_csv=GENERATED_MANIFEST_CSV,
    )

    run_reconstruction(
        manifest_csv=GENERATED_MANIFEST_CSV,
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