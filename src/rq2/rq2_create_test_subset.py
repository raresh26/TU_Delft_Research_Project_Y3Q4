from pathlib import Path
import re
import pandas as pd


# ============================================================
# CONFIGURATION — CHANGE THESE PATHS
# ============================================================

# Text file containing all clean TIMIT TEST wav paths, one path per line.
TIMIT_TEST_WAV_TXT = "../../csv_files/clean_TIMIT/TIMIT_TEST_WAV.txt"

# CSV containing the split recorded reverberant TEST files.
# It can either have columns:
# timestamp, clean_path, recorded_path
# OR no header with those three values in each row.
REVERB_TEST_METADATA_CSV = "../../csv_files/recordings_csv/natural_reverb_test_metadata.csv"

OUTPUT_DIR = Path("../../csv_files/rq2_test")

N_UTTERANCES = 5
RANDOM_SEED = 42

# Recommended: exclude SA1/SA2 because they are repeated across TIMIT speakers.
EXCLUDE_SA_SENTENCES = True

# Recommended for RQ2: one iteration per speaker/mic condition.
# This gives 100 clean utterances and 100 * 2 * 4 = 800 reverb files.
USE_ONE_ITERATION_PER_SPEAKER_MIC = True


# ============================================================
# HELPERS
# ============================================================

def normalize_path_string(path: str) -> str:
    """Normalize path separators and casing for matching."""
    return str(path).replace("\\", "/").strip()


def extract_timit_id(path: str) -> str:
    """
    Extract a stable TIMIT-relative ID from a path.

    Example:
    C:/.../TIMIT16kHz/TEST/DR3/MJMP0/SX123.WAV
    becomes:
    TEST/DR3/MJMP0/SX123.WAV
    """
    p = normalize_path_string(path)
    p_upper = p.upper()

    for split in ["/TEST/", "/TRAIN/"]:
        idx = p_upper.find(split)
        if idx != -1:
            return p_upper[idx + 1:]

    # If path starts directly with TEST/... or TRAIN/...
    for split in ["TEST/", "TRAIN/"]:
        idx = p_upper.find(split)
        if idx != -1:
            return p_upper[idx:]

    raise ValueError(f"Could not extract TIMIT ID from path: {path}")


def is_sa_sentence(timit_id: str) -> bool:
    """Return True for SA1/SA2 utterances."""
    filename = Path(timit_id).name.upper()
    return filename.startswith("SA1") or filename.startswith("SA2")


def read_clean_timit_list(path_txt: str) -> pd.DataFrame:
    """Read clean TIMIT TEST paths from a txt file."""
    path_txt = Path(path_txt)

    if not path_txt.exists():
        raise FileNotFoundError(f"Missing TIMIT TEST txt file: {path_txt}")

    paths = []
    with open(path_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip().strip('"')
            if line:
                paths.append(line)

    df = pd.DataFrame({"clean_path": paths})
    df["utterance_id"] = df["clean_path"].map(extract_timit_id)

    if EXCLUDE_SA_SENTENCES:
        df = df[~df["utterance_id"].map(is_sa_sentence)].copy()

    df = df.drop_duplicates("utterance_id").reset_index(drop=True)

    return df


def read_reverb_metadata(csv_path: str) -> pd.DataFrame:
    """
    Read natural reverb metadata.

    Supports either:
    1. Header CSV with clean_path and recorded_path columns.
    2. Headerless CSV with columns:
       timestamp, clean_path, recorded_path
    """
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing reverb metadata CSV: {csv_path}")

    raw = pd.read_csv(csv_path, header=None)

    # Detect if first row is actually a header
    first_row_values = [str(x).strip() for x in raw.iloc[0].tolist()]
    first_row_lower = [x.lower() for x in first_row_values]

    if "clean_path" in first_row_lower and (
        "recorded_path" in first_row_lower or "reverb_path" in first_row_lower
    ):
        header = first_row_lower
        raw = raw.iloc[1:].copy()
        raw.columns = header
    else:
        if raw.shape[1] < 3:
            raise ValueError(
                "Expected at least 3 columns: timestamp, clean_path, recorded_path"
            )

        raw = raw.iloc[:, :3].copy()
        raw.columns = ["timestamp", "clean_path", "recorded_path"]

    if "reverb_path" in raw.columns and "recorded_path" not in raw.columns:
        raw = raw.rename(columns={"reverb_path": "recorded_path"})

    required = {"clean_path", "recorded_path"}
    missing = required - set(raw.columns)
    if missing:
        raise KeyError(f"Missing required columns in reverb metadata: {missing}")

    if "timestamp" not in raw.columns:
        raw["timestamp"] = raw["recorded_path"].map(parse_timestamp_from_recorded_path)

    raw["clean_path"] = raw["clean_path"].astype(str)
    raw["recorded_path"] = raw["recorded_path"].astype(str)
    raw["utterance_id"] = raw["clean_path"].map(extract_timit_id)

    if EXCLUDE_SA_SENTENCES:
        raw = raw[~raw["utterance_id"].map(is_sa_sentence)].copy()

    # Parse speaker/mic from recorded filename if not already present
    if "speaker_playback" not in raw.columns:
        raw["speaker_playback"] = raw["recorded_path"].map(parse_speaker_from_recorded_path)

    if "microphone" not in raw.columns:
        raw["microphone"] = raw["recorded_path"].map(parse_mic_from_recorded_path)

    return raw.reset_index(drop=True)


def parse_timestamp_from_recorded_path(path: str) -> str:
    """
    Extract timestamp from filename such as:
    reverb_20260513_173336_ch1_SX26_ch1.wav
    """
    stem = Path(normalize_path_string(path)).stem
    match = re.search(r"reverb_(\d{8}_\d{6})_", stem)
    if match:
        return match.group(1)
    return "unknown"


def parse_speaker_from_recorded_path(path: str) -> str:
    """
    Extract playback speaker/channel from filename.

    Example:
    reverb_20260513_173336_ch1_SX26_ch4.wav -> S1
    reverb_20260513_173336_ch2_SX26_ch4.wav -> S2
    """
    stem = Path(normalize_path_string(path)).stem

    match = re.search(r"reverb_\d{8}_\d{6}_(ch[12])_", stem, re.IGNORECASE)
    if not match:
        return "unknown"

    ch = match.group(1).lower()
    return "S1" if ch == "ch1" else "S2"


def parse_mic_from_recorded_path(path: str) -> str:
    """
    Extract microphone channel from filename.

    Example:
    reverb_20260513_173336_ch1_SX26_ch4.wav -> M4
    """
    stem = Path(normalize_path_string(path)).stem

    match = re.search(r"_(ch[1-4])$", stem, re.IGNORECASE)
    if not match:
        return "unknown"

    ch = match.group(1).lower()
    return "M" + ch.replace("ch", "")


def check_file_exists(path: str) -> bool:
    return Path(path).exists()


# ============================================================
# MAIN SELECTION
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    clean_df = read_clean_timit_list(TIMIT_TEST_WAV_TXT)
    reverb_df = read_reverb_metadata(REVERB_TEST_METADATA_CSV)

    print("Clean TEST utterances available:", len(clean_df))
    print("Reverb TEST rows available:", len(reverb_df))
    print("Unique reverb TEST utterances:", reverb_df["utterance_id"].nunique())

    # Keep only utterances that exist in both clean TEST list and reverb metadata
    clean_ids = set(clean_df["utterance_id"])
    reverb_ids = set(reverb_df["utterance_id"])
    common_ids = sorted(clean_ids & reverb_ids)

    print("Common clean/reverb TEST utterances:", len(common_ids))

    if len(common_ids) < N_UTTERANCES:
        raise ValueError(
            f"Requested {N_UTTERANCES} utterances, but only {len(common_ids)} common utterances are available."
        )

    # Select unique utterances
    selected_ids = (
        pd.Series(common_ids)
        .sample(n=N_UTTERANCES, random_state=RANDOM_SEED)
        .tolist()
    )

    selected_ids_set = set(selected_ids)

    # --------------------------------------------------------
    # Clean test set: one clean path per selected utterance
    # --------------------------------------------------------
    clean_selected = clean_df[clean_df["utterance_id"].isin(selected_ids_set)].copy()
    clean_selected = clean_selected.sort_values("utterance_id").reset_index(drop=True)

    clean_out = clean_selected[["utterance_id", "clean_path"]].copy()
    clean_out = clean_out.rename(columns={"clean_path": "path_wav"})
    clean_out["input_condition"] = "clean"

    clean_tsv = OUTPUT_DIR / f"rq2_clean_test_{N_UTTERANCES}.tsv"
    clean_out.to_csv(clean_tsv, sep="\t", index=False)

    # --------------------------------------------------------
    # Natural reverb test set
    # --------------------------------------------------------
    reverb_selected = reverb_df[reverb_df["utterance_id"].isin(selected_ids_set)].copy()

    selected_reverb_rows = []

    if USE_ONE_ITERATION_PER_SPEAKER_MIC:
        # For each utterance and each speaker/mic pair, keep one recording.
        for utterance_id, group_utt in reverb_selected.groupby("utterance_id"):
            for (speaker, mic), group_cond in group_utt.groupby(["speaker_playback", "microphone"]):
                # Sort so choice is deterministic, then take one row.
                group_cond = group_cond.sort_values(["timestamp", "recorded_path"])
                selected_reverb_rows.append(group_cond.iloc[0])
    else:
        # Keep all available iterations/recordings.
        selected_reverb_rows = [row for _, row in reverb_selected.iterrows()]

    reverb_out = pd.DataFrame(selected_reverb_rows).reset_index(drop=True)
    reverb_out = reverb_out.sort_values(
        ["utterance_id", "speaker_playback", "microphone", "timestamp"]
    ).reset_index(drop=True)

    reverb_out["input_condition"] = "natural_reverb"

    reverb_csv = OUTPUT_DIR / f"rq2_natural_reverb_test_{N_UTTERANCES}.csv"
    reverb_out.to_csv(reverb_csv, index=False)

    # --------------------------------------------------------
    # Save selected utterance IDs and report
    # --------------------------------------------------------
    selected_ids_path = OUTPUT_DIR / f"rq2_selected_utterances_{N_UTTERANCES}.txt"
    with open(selected_ids_path, "w", encoding="utf-8") as f:
        for utt_id in selected_ids:
            f.write(utt_id + "\n")

    report_path = OUTPUT_DIR / f"rq2_selection_report_{N_UTTERANCES}.txt"

    condition_counts = (
        reverb_out
        .groupby(["speaker_playback", "microphone"])
        .size()
        .reset_index(name="count")
    )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Requested utterances: {N_UTTERANCES}\n")
        f.write(f"Selected clean utterances: {len(clean_out)}\n")
        f.write(f"Selected natural reverb rows: {len(reverb_out)}\n\n")
        f.write("Condition counts:\n")
        f.write(condition_counts.to_string(index=False))
        f.write("\n\n")
        f.write("Expected reverb rows if complete: ")
        f.write(str(N_UTTERANCES * 2 * 4))
        f.write("\n")

    print("\nSaved:")
    print(" ", clean_tsv)
    print(" ", reverb_csv)
    print(" ", selected_ids_path)
    print(" ", report_path)

    print("\nClean rows:", len(clean_out))
    print("Natural reverb rows:", len(reverb_out))

    print("\nNatural reverb condition counts:")
    print(condition_counts)

    print("\nExample clean rows:")
    print(clean_out.head())

    print("\nExample natural reverb rows:")
    print(reverb_out[[
        "utterance_id",
        "clean_path",
        "recorded_path",
        "speaker_playback",
        "microphone",
        "timestamp",
    ]].head())


#main()
clean_tsv = "../../csv_files/rq2_test/rq2_clean_test_100.tsv"
reverb_tsv = "../../csv_files/rq2_test/rq2_natural_reverb_test_100_preprocessed.tsv"

out_dir = Path("../../csv_files/rq2_test")
out_dir.mkdir(parents=True, exist_ok=True)

clean = pd.read_csv(clean_tsv, sep="\t")
reverb = pd.read_csv(reverb_tsv, sep="\t")

# Pick first 5 clean utterances
if "utterance_id" not in clean.columns:
    raise KeyError("Clean TSV must contain utterance_id")

selected_ids = clean["utterance_id"].drop_duplicates().head(5).tolist()

clean_5 = clean[clean["utterance_id"].isin(selected_ids)].copy()
reverb_5 = reverb[reverb["utterance_id"].isin(selected_ids)].copy()

clean_5.to_csv(out_dir / "rq2_clean_test_5.tsv", sep="\t", index=False)
reverb_5.to_csv(out_dir / "rq2_natural_reverb_test_5_preprocessed.tsv", sep="\t", index=False)

print("Saved clean mini test:", len(clean_5))
print("Saved reverb mini test:", len(reverb_5))
print("Selected utterances:", selected_ids)

if {"speaker_playback", "microphone"}.issubset(reverb_5.columns):
    print(reverb_5.groupby(["speaker_playback", "microphone"]).size())