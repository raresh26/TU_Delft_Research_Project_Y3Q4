from pathlib import Path
from math import gcd
import time

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

try:
    import pyloudnorm as pyln
except ImportError as exc:
    raise ImportError(
        "Missing pyloudnorm. Install it with: pip install pyloudnorm==0.2.0"
    ) from exc

# If this import fails, use: import setup_methods as sm
try:
    from rp_efficient_auditory_coding_reverberation.first_steps import setup_methods as sm
except ImportError:
    import setup_methods as sm


# ============================================================
# CONFIGURATION — CHANGE THESE PATHS
# ============================================================

# Your manually selected 16 clean/reverb pairs before preprocessing.
# Must contain at least: clean_path, recorded_path.
SUBJECTIVE_RAW_CSV = "../../csv_files/rq3_subjective/rq3_subjective_reverb_16.csv"

# Output from preprocess_recorded_data_training.py.
# Must contain at least: clean_path, path_wav.
REVERB_PREPROCESSED_TSV = "../../csv_files/rq3_subjective/rq3_subjective_reverb_16_preprocessed.tsv"

# Use the larger 4600-trained dictionaries for RQ3 subjective audio.
# CHANGE THESE to your actual .jld2 dictionary paths.
D_REVERB_PATH = "../../trained_kernels/Results_recorded_TIMIT_reverb_4800_samples/kernels_it27000.jld2"
D_CLEAN_PATH = "../../trained_kernels/Results_TIMIT_clean_full_training_personal/kernels_it27000.jld2"

# Automatically generated manifest and outputs.
OUTPUT_DIR = Path("../../csv_files/rq3_subjective")
GENERATED_CLEAN_TSV = OUTPUT_DIR / "rq3_subjective_clean_16_generated.tsv"
GENERATED_MANIFEST_CSV = OUTPUT_DIR / "rq3_subjective_manifest_16_fixed_650_kps.csv"

EXPERIMENT_TAG = "fixed_650_kps"
OUTPUT_RESULTS_CSV = OUTPUT_DIR / f"rq3_subjective_reconstruction_results_16_{EXPERIMENT_TAG}.csv"
OUTPUT_AUDIO_DIR = Path(f"../../data_set/RQ3_subjective_reconstructions_16_{EXPERIMENT_TAG}")

# Loudness-normalized listening-set outputs.
LOUDNESS_NORMALIZED_AUDIO_DIR = Path(
    f"../../data_set/RQ3_subjective_listening_set_16_{EXPERIMENT_TAG}_loudness_normalized"
)
LOUDNESS_INDEX_CSV = OUTPUT_DIR / f"rq3_subjective_listening_set_16_{EXPERIMENT_TAG}_loudness_index.csv"

# Reconstruction settings.
TARGET_FS = 16000
APPLY_NORMALIZATION = True
SAVE_AUDIO = True
RESUME = True
OVERWRITE = False
ROW_LIMIT = None  # Set to 1 for a first test, then None for the full run.

# Fixed subjective-test budget: same kernels/second for both dictionaries.
# For each input signal, K_i = round(TARGET_ACTIVATIONS_PER_SECOND * duration_sec).
TARGET_ACTIVATIONS_PER_SECOND = 650
STOP_TYPE = "iterations_per_second"  # Other option: "abs_amplitude"
STOP_CONDITION = TARGET_ACTIVATIONS_PER_SECOND

# Loudness normalization settings for the final listening set.
# -23 LUFS is the EBU R128 reference. If clipping warnings occur often, use -26 LUFS.
APPLY_LOUDNESS_NORMALIZATION = True
TARGET_LUFS = -23.0
PEAK_LIMIT = 0.99
LOUDNESS_SUBTYPE = "PCM_16"  # Good compatibility for listening-test software.


# ============================================================
# PATH / DATA HELPERS
# ============================================================

def normalize_path_string(path: str) -> str:
    return str(path).replace("\\", "/").strip().strip('"')


def extract_timit_id(path: str) -> str:
    """
    Convert a full TIMIT path to a stable TIMIT-relative ID.

    Example:
    C:/.../TIMIT16kHz/TEST/DR1/FJEM0/SX4.WAV
    becomes:
    TEST/DR1/FJEM0/SX4.WAV
    """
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
    """Make a safe filename component."""
    text = str(text)
    for ch in [":", "\\", "/", " ", "\t", "\n", "(", ")", "[", "]"]:
        text = text.replace(ch, "_")
    return text.replace(".WAV", "").replace(".wav", "")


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


def load_audio_for_loudness(path, target_fs=16000):
    """
    Load audio for the final listening set. This function does NOT peak-normalize,
    because loudness normalization should determine the final presentation level.
    """
    return load_audio_mono(
        path=path,
        target_fs=target_fs,
        apply_normalization=False,
    )


def compute_srr_db(x, residual, eps=1e-12):
    """
    Signal-to-residual ratio in dB.
    The signal is the MP input, and the residual is x - reconstruction.
    """
    signal_energy = np.sum(x ** 2)
    residual_energy = np.sum(residual ** 2)
    return 10.0 * np.log10((signal_energy + eps) / (residual_energy + eps))


def infer_stopped_by(encoded_audio, residual, stop_type, stop_condition):
    """
    The original matching_pursuit function does not explicitly return why it stopped.
    We infer it from the chosen stopping mode.
    """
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
    """
    Convert the user-level stopping setting to the setting expected by matching_pursuit().

    For subjective RQ3, stop_type="iterations_per_second" means:
        K_i = round(stop_condition * duration_sec)
    and matching_pursuit is called with:
        stop_type="iterations"
        stop_condition=K_i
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
# LOUDNESS NORMALIZATION HELPERS
# ============================================================

def loudness_normalize_audio(x, fs, target_lufs=-23.0, peak_limit=0.99):
    """
    Normalize one audio signal to target integrated loudness using pyloudnorm.
    If the result exceeds peak_limit, scale it down to avoid clipping.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)

    if len(x) == 0 or np.max(np.abs(x)) < 1e-10:
        return x, {
            "lufs_before": np.nan,
            "lufs_after": np.nan,
            "peak_before": 0.0,
            "peak_after": 0.0,
            "peak_limited": False,
            "gain_db": np.nan,
        }

    meter = pyln.Meter(fs)

    peak_before = float(np.max(np.abs(x)))
    lufs_before = float(meter.integrated_loudness(x))

    y = pyln.normalize.loudness(x, lufs_before, target_lufs)
    peak_after_loudness = float(np.max(np.abs(y)))
    peak_limited = False

    if peak_after_loudness > peak_limit:
        y = y * (peak_limit / peak_after_loudness)
        peak_limited = True

    peak_after = float(np.max(np.abs(y)))
    lufs_after = float(meter.integrated_loudness(y))

    gain_db = lufs_after - lufs_before

    return y.astype(np.float32), {
        "lufs_before": lufs_before,
        "lufs_after": lufs_after,
        "peak_before": peak_before,
        "peak_after": peak_after,
        "peak_limited": peak_limited,
        "gain_db": gain_db,
    }


def save_loudness_normalized_copy(
    source_path,
    output_path,
    target_fs=16000,
    target_lufs=-23.0,
    peak_limit=0.99,
    subtype="PCM_16",
):
    x, fs = load_audio_for_loudness(source_path, target_fs=target_fs)
    y, info = loudness_normalize_audio(
        x=x,
        fs=fs,
        target_lufs=target_lufs,
        peak_limit=peak_limit,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, y, fs, subtype=subtype)

    info["fs"] = fs
    info["duration_sec"] = len(y) / fs
    return info


def build_listening_items(manifest_csv, results_csv):
    """
    Build the 6 files per utterance needed for subjective testing:
      1. clean input/reference
      2. natural reverberant input
      3. clean input reconstructed with D_clean
      4. clean input reconstructed with D_reverb
      5. reverb input reconstructed with D_clean
      6. reverb input reconstructed with D_reverb
    """
    manifest = pd.read_csv(manifest_csv)
    results = pd.read_csv(results_csv)

    if "status" in results.columns:
        results_ok = results[results["status"] == "ok"].copy()
    else:
        results_ok = results.copy()

    items = []

    # Original clean inputs: one per utterance.
    clean_inputs = (
        manifest[manifest["input_condition"] == "clean"]
        .drop_duplicates("utterance_id")
        .copy()
    )

    for _, row in clean_inputs.iterrows():
        items.append({
            "utterance_id": row["utterance_id"],
            "source_type": "input",
            "condition_code": "A_clean_input",
            "condition_label": "Clean input",
            "input_condition": "clean",
            "dictionary_name": "",
            "source_path": row["input_path"],
            "speaker_playback": row.get("speaker_playback", ""),
            "microphone": row.get("microphone", ""),
            "sex": row.get("sex", ""),
        })

    # Original/preprocessed natural reverb inputs: one per utterance.
    reverb_inputs = (
        manifest[manifest["input_condition"] == "natural_reverb"]
        .drop_duplicates("utterance_id")
        .copy()
    )

    for _, row in reverb_inputs.iterrows():
        items.append({
            "utterance_id": row["utterance_id"],
            "source_type": "input",
            "condition_code": "B_natural_reverb_input",
            "condition_label": "Natural reverb input",
            "input_condition": "natural_reverb",
            "dictionary_name": "",
            "source_path": row["input_path"],
            "speaker_playback": row.get("speaker_playback", ""),
            "microphone": row.get("microphone", ""),
            "sex": row.get("sex", ""),
        })

    # Reconstructed audio files.
    for _, row in results_ok.iterrows():
        input_condition = row["input_condition"]
        dictionary_name = row["dictionary_name"]

        if input_condition == "clean" and dictionary_name == "D_clean":
            condition_code = "C_clean_recon_D_clean"
            condition_label = "Clean reconstructed with D_clean"
        elif input_condition == "clean" and dictionary_name == "D_reverb":
            condition_code = "D_clean_recon_D_reverb"
            condition_label = "Clean reconstructed with D_reverb"
        elif input_condition == "natural_reverb" and dictionary_name == "D_clean":
            condition_code = "E_reverb_recon_D_clean"
            condition_label = "Reverb reconstructed with D_clean"
        elif input_condition == "natural_reverb" and dictionary_name == "D_reverb":
            condition_code = "F_reverb_recon_D_reverb"
            condition_label = "Reverb reconstructed with D_reverb"
        else:
            condition_code = f"Z_{safe_name(input_condition)}_{safe_name(dictionary_name)}"
            condition_label = f"{input_condition} reconstructed with {dictionary_name}"

        reconstruction_path = row.get("reconstruction_path", "")
        if not isinstance(reconstruction_path, str) or reconstruction_path.strip() == "":
            continue

        items.append({
            "utterance_id": row["utterance_id"],
            "source_type": "reconstruction",
            "condition_code": condition_code,
            "condition_label": condition_label,
            "input_condition": input_condition,
            "dictionary_name": dictionary_name,
            "source_path": reconstruction_path,
            "speaker_playback": row.get("speaker_playback", ""),
            "microphone": row.get("microphone", ""),
            "sex": row.get("sex", ""),
        })

    items_df = pd.DataFrame(items)
    items_df = items_df.sort_values(["utterance_id", "condition_code"]).reset_index(drop=True)
    return items_df


def create_loudness_normalized_listening_set(
    manifest_csv,
    results_csv,
    output_audio_dir,
    output_index_csv,
    target_fs=16000,
    target_lufs=-23.0,
    peak_limit=0.99,
    subtype="PCM_16",
):
    output_audio_dir = Path(output_audio_dir)
    output_index_csv = Path(output_index_csv)
    output_audio_dir.mkdir(parents=True, exist_ok=True)
    output_index_csv.parent.mkdir(parents=True, exist_ok=True)

    items = build_listening_items(manifest_csv, results_csv)
    rows = []

    for _, item in items.iterrows():
        utterance_id = item["utterance_id"]
        utterance_safe = safe_name(utterance_id)
        condition_code = item["condition_code"]

        # Keep each utterance in its own folder. This makes it easier to inspect
        # the 6 files belonging to the same trial.
        output_path = output_audio_dir / utterance_safe / f"{utterance_safe}_{condition_code}.wav"

        print(f"Normalizing: {condition_code} | {utterance_id}")

        try:
            info = save_loudness_normalized_copy(
                source_path=item["source_path"],
                output_path=output_path,
                target_fs=target_fs,
                target_lufs=target_lufs,
                peak_limit=peak_limit,
                subtype=subtype,
            )
            status = "ok"
            error = ""
        except Exception as exc:
            info = {
                "fs": target_fs,
                "duration_sec": np.nan,
                "lufs_before": np.nan,
                "lufs_after": np.nan,
                "peak_before": np.nan,
                "peak_after": np.nan,
                "peak_limited": False,
                "gain_db": np.nan,
            }
            status = "error"
            error = str(exc)
            print(f"[LOUDNESS ERROR] {exc}")

        row = item.to_dict()
        row.update(info)
        row["target_lufs"] = target_lufs
        row["peak_limit"] = peak_limit
        row["normalized_path"] = str(output_path) if status == "ok" else ""
        row["status"] = status
        row["error"] = error
        rows.append(row)

    index_df = pd.DataFrame(rows)
    index_df.to_csv(output_index_csv, index=False)

    print("\nSaved loudness-normalized listening set to:", output_audio_dir)
    print("Saved loudness index to:", output_index_csv)

    print("\nFiles per utterance:")
    print(index_df[index_df["status"] == "ok"].groupby("utterance_id").size())

    print("\nCondition counts:")
    print(index_df[index_df["status"] == "ok"].groupby("condition_code").size())

    if "peak_limited" in index_df.columns:
        print("\nPeak-limited files:", int(index_df["peak_limited"].fillna(False).sum()))

    return index_df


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
    subjective_raw_csv = Path(subjective_raw_csv)
    reverb_preprocessed_tsv = Path(reverb_preprocessed_tsv)
    generated_clean_tsv = Path(generated_clean_tsv)
    generated_manifest_csv = Path(generated_manifest_csv)

    if not subjective_raw_csv.exists():
        raise FileNotFoundError(f"Missing raw subjective CSV: {subjective_raw_csv}")

    if not reverb_preprocessed_tsv.exists():
        raise FileNotFoundError(f"Missing preprocessed reverb TSV: {reverb_preprocessed_tsv}")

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

    # Clean inputs: one row per selected utterance.
    clean_cols = ["utterance_id", "clean_path"]
    if "sex" in raw.columns:
        clean_cols.append("sex")

    clean = raw[clean_cols].drop_duplicates("utterance_id").copy()
    clean = clean.rename(columns={"clean_path": "path_wav"})
    clean["input_condition"] = "clean"
    clean = clean.sort_values("utterance_id").reset_index(drop=True)

    generated_clean_tsv.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(generated_clean_tsv, sep="\t", index=False)

    # Reverb inputs: use the preprocessed audio path as input_path.
    reverb = reverb.copy()
    if "speaker_playback" not in reverb.columns:
        reverb["speaker_playback"] = ""
    if "microphone" not in reverb.columns:
        reverb["microphone"] = ""
    if "sex" not in reverb.columns and "sex" in raw.columns:
        reverb = reverb.merge(raw[["utterance_id", "sex"]].drop_duplicates(), on="utterance_id", how="left")

    reverb = reverb.sort_values("utterance_id").reset_index(drop=True)

    rows = []

    # Clean input + both dictionaries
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
                "sex": row.get("sex", ""),
            })

    # Natural reverb input + both dictionaries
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
                "sex": row.get("sex", ""),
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
# RECONSTRUCTION RUNNER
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

            print("Finished matching_pursuit().")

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
                "sex": row.get("sex", ""),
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
                "sex": row.get("sex", ""),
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

    if APPLY_LOUDNESS_NORMALIZATION:
        create_loudness_normalized_listening_set(
            manifest_csv=GENERATED_MANIFEST_CSV,
            results_csv=OUTPUT_RESULTS_CSV,
            output_audio_dir=LOUDNESS_NORMALIZED_AUDIO_DIR,
            output_index_csv=LOUDNESS_INDEX_CSV,
            target_fs=TARGET_FS,
            target_lufs=TARGET_LUFS,
            peak_limit=PEAK_LIMIT,
            subtype=LOUDNESS_SUBTYPE,
        )

main()
