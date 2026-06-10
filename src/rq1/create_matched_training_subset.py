from pathlib import Path
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

N_UNIQUE = 1000
RANDOM_SEED = 42

# Recommended for a small subset: exclude SA1/SA2 because they are repeated
# across all TIMIT speakers. Set False if you want to sample from all 4620.
EXCLUDE_SA_SENTENCES = True

NATURAL_REVERB_METADATA_CSV = Path("../csv_files/natural_reverb_train_metadata.csv")
TIMIT_TRAIN_WAV_TXT = Path("TIMIT_TRAIN_WAV.txt")

OUTPUT_DIR = Path("matched_training_subset_1000")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# PATH HELPERS
# ============================================================

def normalize_path(path: str) -> str:
    return str(path).replace("\\", "/")


def clean_id_from_path(path: str) -> str:
    """
    Convert paths with different drive/root prefixes into the same ID.

    Example:
        E:/TIMIT/TRAIN/DR3/MMSM0/SX26.WAV
        C:/patrut/TIMIT16kHz/TIMIT16kHz/TRAIN/DR3/MMSM0/SX26.WAV

    both become:
        TRAIN/DR3/MMSM0/SX26.WAV
    """
    path = normalize_path(path).upper()
    idx = path.find("TRAIN/")

    if idx == -1:
        raise ValueError(f"Could not find TRAIN/ in path: {path}")

    return path[idx:]


def sentence_name_from_clean_id(clean_id: str) -> str:
    return Path(clean_id).stem.upper()


def dialect_region_from_clean_id(clean_id: str) -> str:
    parts = clean_id.split("/")
    return parts[1] if len(parts) > 1 else "UNKNOWN"


def timit_speaker_from_clean_id(clean_id: str) -> str:
    parts = clean_id.split("/")
    return parts[2] if len(parts) > 2 else "UNKNOWN"


# ============================================================
# MAIN
# ============================================================

def main():
    # --------------------------------------------------------
    # Load files
    # --------------------------------------------------------

    reverb_df = pd.read_csv(NATURAL_REVERB_METADATA_CSV)

    with open(TIMIT_TRAIN_WAV_TXT, "r", encoding="utf-8", errors="replace") as f:
        clean_paths = [line.strip() for line in f if line.strip()]

    clean_df = pd.DataFrame({"txt_clean_path": clean_paths})

    # --------------------------------------------------------
    # Create common utterance IDs
    # --------------------------------------------------------

    clean_df["clean_id"] = clean_df["txt_clean_path"].map(clean_id_from_path)
    clean_df["sentence"] = clean_df["clean_id"].map(sentence_name_from_clean_id)
    clean_df["dialect_region"] = clean_df["clean_id"].map(dialect_region_from_clean_id)
    clean_df["timit_speaker"] = clean_df["clean_id"].map(timit_speaker_from_clean_id)

    reverb_df["clean_id"] = reverb_df["clean_path"].map(clean_id_from_path)
    reverb_df["sentence"] = reverb_df["clean_id"].map(sentence_name_from_clean_id)
    reverb_df["dialect_region"] = reverb_df["clean_id"].map(dialect_region_from_clean_id)
    reverb_df["timit_speaker"] = reverb_df["clean_id"].map(timit_speaker_from_clean_id)

    # This is the 2 speakers x 4 microphones condition
    reverb_df["condition"] = (
        reverb_df["speaker_playback"].astype(str)
        + "_"
        + reverb_df["microphone"].astype(str)
    )

    # --------------------------------------------------------
    # Keep only utterances present in both files
    # --------------------------------------------------------

    available_clean_ids = sorted(
        set(clean_df["clean_id"]) & set(reverb_df["clean_id"])
    )

    eligible_clean_df = (
        clean_df[clean_df["clean_id"].isin(available_clean_ids)]
        .drop_duplicates("clean_id")
        .copy()
    )

    if EXCLUDE_SA_SENTENCES:
        eligible_clean_df = eligible_clean_df[
            ~eligible_clean_df["sentence"].isin(["SA1", "SA2"])
        ].copy()

    if len(eligible_clean_df) < N_UNIQUE:
        raise ValueError(
            f"Requested {N_UNIQUE} utterances, but only "
            f"{len(eligible_clean_df)} are eligible."
        )

    # --------------------------------------------------------
    # Select unique clean utterances
    # --------------------------------------------------------

    selected_clean_df = (
        eligible_clean_df
        .sample(n=N_UNIQUE, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )

    conditions = sorted(reverb_df["condition"].unique())

    if len(conditions) != 8:
        print("[WARNING] Expected 8 speaker/microphone conditions.")
        print("Found:", conditions)

    selected_reverb_rows = []

    for i, clean_row in selected_clean_df.iterrows():
        clean_id = clean_row["clean_id"]

        # Cycle through the 8 conditions to force balance.
        target_condition = conditions[i % len(conditions)]

        candidates = reverb_df[
            (reverb_df["clean_id"] == clean_id)
            & (reverb_df["condition"] == target_condition)
        ].copy()

        # Fallback if the target condition is missing.
        if len(candidates) == 0:
            candidates = reverb_df[reverb_df["clean_id"] == clean_id].copy()

        # Each utterance was recorded in two iterations.
        # Balance these too by alternating between available timestamps.
        timestamps = sorted(candidates["timestamp"].unique())
        target_timestamp = timestamps[i % len(timestamps)]

        candidates_timestamp = candidates[candidates["timestamp"] == target_timestamp]

        if len(candidates_timestamp) == 0:
            candidates_timestamp = candidates

        # There should normally be exactly one row here.
        selected_row = candidates_timestamp.sample(
            n=1,
            random_state=RANDOM_SEED + i,
        ).iloc[0]

        selected_reverb_rows.append(selected_row)

    matched_reverb_df = pd.DataFrame(selected_reverb_rows)

    # Add the original path from TIMIT_TRAIN_WAV.txt too.
    id_to_txt_clean_path = dict(
        zip(clean_df["clean_id"], clean_df["txt_clean_path"])
    )

    matched_reverb_df["txt_clean_path"] = matched_reverb_df["clean_id"].map(
        id_to_txt_clean_path
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    reverb_csv = OUTPUT_DIR / "natural_reverb_train_matched_1000_one_per_utterance.csv"
    matched_reverb_df.to_csv(reverb_csv, index=False)

    # Use this clean TSV if the clean_path column in the metadata points to
    # your current local TIMIT location.
    clean_tsv_from_metadata = OUTPUT_DIR / "clean_train_matched_1000_from_metadata.tsv"
    pd.DataFrame({
        "path_wav": matched_reverb_df["clean_path"]
    }).to_csv(clean_tsv_from_metadata, sep="\t", index=False)

    # Use this clean TSV if TIMIT_TRAIN_WAV.txt contains the correct local paths.
    clean_tsv_from_txt = OUTPUT_DIR / "clean_train_matched_1000_from_TIMIT_TRAIN_WAV_txt.tsv"
    pd.DataFrame({
        "path_wav": matched_reverb_df["txt_clean_path"]
    }).to_csv(clean_tsv_from_txt, sep="\t", index=False)

    selected_ids_txt = OUTPUT_DIR / "selected_clean_ids_1000.txt"
    selected_ids_txt.write_text(
        "\n".join(matched_reverb_df["clean_id"]) + "\n",
        encoding="utf-8",
    )

    debug_csv = OUTPUT_DIR / "selection_debug_1000.csv"
    debug_columns = [
        "clean_id",
        "txt_clean_path",
        "clean_path",
        "recorded_path",
        "timestamp",
        "condition",
        "speaker_playback",
        "microphone",
        "dialect_region",
        "timit_speaker",
        "sentence",
    ]
    matched_reverb_df[debug_columns].to_csv(debug_csv, index=False)

    report_path = OUTPUT_DIR / "selection_report_1000.txt"

    report_lines = [
        f"Requested unique utterances: {N_UNIQUE}",
        f"Excluded SA1/SA2: {EXCLUDE_SA_SENTENCES}",
        f"Total TIMIT txt paths: {len(clean_df)}",
        f"Unique TIMIT txt clean IDs: {clean_df['clean_id'].nunique()}",
        f"Metadata rows: {len(reverb_df)}",
        f"Unique metadata clean IDs: {reverb_df['clean_id'].nunique()}",
        f"Intersection: {len(available_clean_ids)}",
        f"Eligible after SA exclusion: {len(eligible_clean_df)}",
        f"Selected unique clean IDs: {matched_reverb_df['clean_id'].nunique()}",
        f"Selected reverberant rows: {len(matched_reverb_df)}",
        "",
        "Condition counts:",
        matched_reverb_df.groupby(["speaker_playback", "microphone"]).size().to_string(),
        "",
        "Number of unique timestamps selected:",
        str(matched_reverb_df["timestamp"].nunique()),
        "",
        "Dialect region counts:",
        matched_reverb_df.groupby("dialect_region").size().sort_index().to_string(),
        "",
        "Number of TIMIT speakers:",
        str(matched_reverb_df["timit_speaker"].nunique()),
    ]

    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n".join(report_lines))
    print()
    print("Saved outputs to:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
