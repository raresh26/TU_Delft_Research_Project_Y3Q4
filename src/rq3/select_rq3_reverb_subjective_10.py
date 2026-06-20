from pathlib import Path
import re
import pandas as pd


# ============================================================
# CONFIGURATION — CHANGE THESE PATHS
# ============================================================

# Use the FULL preprocessed natural reverb TEST TSV if you have it.
# It must contain at least:
# utterance_id, path_wav, clean_path, speaker_playback, microphone
#
# If you only have rq2_natural_reverb_test_100_preprocessed.tsv,
# this will only work if your manually selected utterances are inside that subset.
FULL_REVERB_PREPROCESSED_TSV = "../../csv_files/rq2_test/rq2_natural_reverb_test_100_preprocessed.tsv"

OUTPUT_DIR = Path("../../csv_files/rq3_subjective")

OUTPUT_CLEAN_TSV = OUTPUT_DIR / "rq3_subjective_clean_10.tsv"
OUTPUT_REVERB_OPTIONS_CSV = OUTPUT_DIR / "rq3_subjective_reverb_options_10.csv"
OUTPUT_REVERB_SELECTED_TSV = OUTPUT_DIR / "rq3_subjective_reverb_10.tsv"
OUTPUT_SELECTED_PAIRS_CSV = OUTPUT_DIR / "rq3_subjective_clean_reverb_pairs_10.csv"

# Choose one reverb recording per clean utterance.
# The code cycles through the 8 speaker/mic combinations to keep them balanced.
AUTO_SELECT_BALANCED_SPEAKER_MIC = True


# ============================================================
# YOUR SELECTED CLEAN FILES
# ============================================================

SELECTED_CLEAN_PATHS = [
    # Women
    r"C:\TUDelft\YEAR 3\Research Project - Q4\TIMIT16kHz\TIMIT16kHz\TEST\DR1\FJEM0\SX4.WAV",
    r"C:\TUDelft\YEAR 3\Research Project - Q4\TIMIT16kHz\TIMIT16kHz\TEST\DR2\FRAM1\SX10.WAV",
    r"C:\TUDelft\YEAR 3\Research Project - Q4\TIMIT16kHz\TIMIT16kHz\TEST\DR4\FREW0\SX110.WAV",
    r"C:\TUDelft\YEAR 3\Research Project - Q4\TIMIT16kHz\TIMIT16kHz\TEST\DR7\FISB0\SX229.WAV",
    r"C:\TUDelft\YEAR 3\Research Project - Q4\TIMIT16kHz\TIMIT16kHz\TEST\DR5\FHES0\SX389.WAV",

    # Men
    r"C:\TUDelft\YEAR 3\Research Project - Q4\TIMIT16kHz\TIMIT16kHz\TEST\DR3\MGJF0\SX101.WAV",
    r"C:\TUDelft\YEAR 3\Research Project - Q4\TIMIT16kHz\TIMIT16kHz\TEST\DR5\MCMB0\SI1898.WAV",
    r"C:\TUDelft\YEAR 3\Research Project - Q4\TIMIT16kHz\TIMIT16kHz\TEST\DR6\MJFC0\SI1663.WAV",
    r"C:\TUDelft\YEAR 3\Research Project - Q4\TIMIT16kHz\TIMIT16kHz\TEST\DR7\MKDR0\SX103.WAV",
    r"C:\TUDelft\YEAR 3\Research Project - Q4\TIMIT16kHz\TIMIT16kHz\TEST\DR8\MJLN0\SX99.WAV",
]


# ============================================================
# HELPERS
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


def require_columns(df, required, name):
    missing = set(required) - set(df.columns)
    if missing:
        raise KeyError(f"{name} is missing required columns: {missing}")


def make_clean_selected_df(clean_paths):
    rows = []

    for path in clean_paths:
        utterance_id = extract_timit_id(path)
        rows.append({
            "utterance_id": utterance_id,
            "path_wav": path,
            "input_condition": "clean",
        })

    df = pd.DataFrame(rows)

    if df["utterance_id"].duplicated().any():
        duplicated = df[df["utterance_id"].duplicated()]["utterance_id"].tolist()
        raise ValueError(f"Duplicate selected utterance IDs: {duplicated}")

    return df


def normalize_reverb_df(reverb_df):
    """
    Make sure the reverb dataframe has utterance_id and condition labels.
    """
    if "utterance_id" not in reverb_df.columns:
        if "clean_path" not in reverb_df.columns:
            raise KeyError("Reverb TSV must contain either utterance_id or clean_path.")
        reverb_df["utterance_id"] = reverb_df["clean_path"].map(extract_timit_id)

    if "speaker_playback" not in reverb_df.columns:
        reverb_df["speaker_playback"] = "unknown"

    if "microphone" not in reverb_df.columns:
        reverb_df["microphone"] = "unknown"

    reverb_df["utterance_id"] = reverb_df["utterance_id"].astype(str).str.upper()
    reverb_df["speaker_playback"] = reverb_df["speaker_playback"].fillna("unknown").astype(str)
    reverb_df["microphone"] = reverb_df["microphone"].fillna("unknown").astype(str)

    return reverb_df


def select_one_reverb_per_utterance(reverb_options, selected_ids):
    """
    Select one reverberant recording per utterance.

    It cycles through available speaker/microphone combinations:
    S1-M1, S1-M2, ..., S2-M4, then repeats.
    """
    condition_order = (
        reverb_options[["speaker_playback", "microphone"]]
        .drop_duplicates()
        .sort_values(["speaker_playback", "microphone"])
        .reset_index(drop=True)
    )

    if len(condition_order) == 0:
        raise ValueError("No speaker/microphone combinations found.")

    selected_rows = []

    for i, utterance_id in enumerate(selected_ids):
        group_utt = reverb_options[reverb_options["utterance_id"] == utterance_id].copy()

        if len(group_utt) == 0:
            raise ValueError(f"No reverberant recordings found for: {utterance_id}")

        target = condition_order.iloc[i % len(condition_order)]
        target_speaker = target["speaker_playback"]
        target_mic = target["microphone"]

        candidate = group_utt[
            (group_utt["speaker_playback"] == target_speaker)
            & (group_utt["microphone"] == target_mic)
        ].copy()

        # Fallback if that exact speaker/mic is not available for this utterance.
        if len(candidate) == 0:
            candidate = group_utt.copy()

        sort_cols = [
            c for c in ["speaker_playback", "microphone", "timestamp", "path_wav"]
            if c in candidate.columns
        ]

        candidate = candidate.sort_values(sort_cols).reset_index(drop=True)
        selected_rows.append(candidate.iloc[0])

    return pd.DataFrame(selected_rows).reset_index(drop=True)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    clean_selected = make_clean_selected_df(SELECTED_CLEAN_PATHS)
    selected_ids = clean_selected["utterance_id"].tolist()
    selected_ids_set = set(selected_ids)

    reverb_df = pd.read_csv(FULL_REVERB_PREPROCESSED_TSV, sep="\t")
    reverb_df = normalize_reverb_df(reverb_df)

    require_columns(
        reverb_df,
        ["utterance_id", "path_wav", "clean_path", "speaker_playback", "microphone"],
        "Preprocessed reverb TSV",
    )

    # Keep all available reverb options for the 10 clean utterances.
    reverb_options = reverb_df[reverb_df["utterance_id"].isin(selected_ids_set)].copy()
    reverb_options = reverb_options.sort_values(
        ["utterance_id", "speaker_playback", "microphone"]
    ).reset_index(drop=True)

    found_ids = set(reverb_options["utterance_id"].unique())
    missing_ids = sorted(selected_ids_set - found_ids)

    if missing_ids:
        print("\nWARNING: These selected clean utterances were not found in the reverb TSV:")
        for utterance_id in missing_ids:
            print(" ", utterance_id)

        print("\nThis probably means you are using a reverb TSV that only contains a subset,")
        print("for example rq2_natural_reverb_test_100_preprocessed.tsv.")
        print("Use the FULL preprocessed natural reverb TEST TSV instead.")
        raise ValueError("Some selected utterances are missing from the reverb metadata.")

    # Save all possible reverb options, so you can inspect the 8 choices per utterance.
    reverb_options.to_csv(OUTPUT_REVERB_OPTIONS_CSV, index=False)

    # Select exactly one reverb recording per clean utterance.
    reverb_selected = select_one_reverb_per_utterance(
        reverb_options=reverb_options,
        selected_ids=selected_ids,
    )

    reverb_selected["input_condition"] = "natural_reverb"

    # Save clean 10 and selected reverb 10.
    clean_selected.to_csv(OUTPUT_CLEAN_TSV, sep="\t", index=False)
    reverb_selected.to_csv(OUTPUT_REVERB_SELECTED_TSV, sep="\t", index=False)

    # Save paired overview.
    pairs = clean_selected[["utterance_id", "path_wav"]].rename(
        columns={"path_wav": "clean_path_selected"}
    ).merge(
        reverb_selected[[
            "utterance_id",
            "path_wav",
            "clean_path",
            "speaker_playback",
            "microphone",
        ]].rename(columns={"path_wav": "reverb_path_selected"}),
        on="utterance_id",
        how="left",
    )

    pairs.to_csv(OUTPUT_SELECTED_PAIRS_CSV, index=False)

    print("\nSaved:")
    print(" ", OUTPUT_CLEAN_TSV)
    print(" ", OUTPUT_REVERB_OPTIONS_CSV)
    print(" ", OUTPUT_REVERB_SELECTED_TSV)
    print(" ", OUTPUT_SELECTED_PAIRS_CSV)

    print("\nClean selected:", len(clean_selected))
    print("Reverb options:", len(reverb_options))
    print("Reverb selected:", len(reverb_selected))

    print("\nExpected if complete:")
    print("10 clean utterances")
    print("80 reverb options = 10 utterances × 2 speakers × 4 microphones")
    print("10 selected reverb recordings")

    print("\nAvailable reverb options per utterance:")
    print(
        reverb_options
        .groupby("utterance_id")
        .size()
        .reset_index(name="n_reverb_options")
    )

    print("\nSelected speaker/microphone counts:")
    print(
        reverb_selected
        .groupby(["speaker_playback", "microphone"])
        .size()
        .reset_index(name="count")
    )

    print("\nSelected clean/reverb pairs:")
    print(pairs[[
        "utterance_id",
        "speaker_playback",
        "microphone",
        "clean_path_selected",
        "reverb_path_selected",
    ]])


main()