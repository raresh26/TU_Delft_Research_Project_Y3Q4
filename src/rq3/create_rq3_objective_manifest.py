from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION — CHANGE THESE PATHS
# ============================================================

# Reuse your already selected/preprocessed RQ2 test files.
# These should contain 100 clean utterances and 800 reverb recordings.
CLEAN_TEST_TSV = "../../csv_files/rq2_test/rq2_clean_test_100.tsv"
REVERB_TEST_TSV = "../../csv_files/rq2_test/rq2_natural_reverb_test_100_preprocessed.tsv"

# Use the larger 4600-trained dictionaries for RQ3 audio-quality evaluation.
# CHANGE THESE to your actual 4600-dictionary paths.
D_CLEAN_PATH = "../../trained_kernels/Results_recorded_TIMIT_reverb_4800_samples/kernels_it27000.jld2"
D_REVERB_PATH = "../../trained_kernels/Results_TIMIT_clean_full_training_personal/kernels_it27000.jld2"

OUTPUT_DIR = Path("../../csv_files/rq3_objective")
OUTPUT_CLEAN_TSV = OUTPUT_DIR / "rq3_clean_test_100.tsv"
OUTPUT_REVERB_TSV = OUTPUT_DIR / "rq3_natural_reverb_test_100.tsv"
OUTPUT_MANIFEST = OUTPUT_DIR / "rq3_manifest_objective_100.csv"
OUTPUT_SELECTED_IDS = OUTPUT_DIR / "rq3_selected_utterances_100.txt"
OUTPUT_REPORT = OUTPUT_DIR / "rq3_selection_report_100.txt"

N_UTTERANCES = 100
RANDOM_SEED = 123

# For RQ3 objective metrics, choose one natural reverb recording per utterance.
# This keeps the objective set at 100 clean + 100 reverb instead of 100 + 800.
BALANCE_REVERB_ACROSS_SPEAKER_MIC = True


# ============================================================
# HELPERS
# ============================================================

def require_columns(df, required, name):
    missing = set(required) - set(df.columns)
    if missing:
        raise KeyError(f"{name} is missing required columns: {missing}")


def normalize_condition_labels(df):
    """
    Make speaker/microphone labels consistent if needed.
    Keeps existing labels if they are already present.
    """
    if "speaker_playback" not in df.columns:
        df["speaker_playback"] = "unknown"

    if "microphone" not in df.columns:
        df["microphone"] = "unknown"

    df["speaker_playback"] = df["speaker_playback"].fillna("unknown").astype(str)
    df["microphone"] = df["microphone"].fillna("unknown").astype(str)

    return df


def select_one_reverb_per_utterance_balanced(reverb_df, selected_ids, random_seed=42):
    """
    Select exactly one natural reverberant recording per utterance.

    If possible, the selected recordings are balanced across speaker/microphone
    combinations by cycling through available conditions.
    """
    selected_ids = sorted(selected_ids)
    reverb_df = reverb_df[reverb_df["utterance_id"].isin(selected_ids)].copy()
    reverb_df = normalize_condition_labels(reverb_df)

    if not {"speaker_playback", "microphone"}.issubset(reverb_df.columns):
        raise KeyError("Reverb TSV must contain speaker_playback and microphone columns.")

    # Available speaker/mic combinations
    condition_order = (
        reverb_df[["speaker_playback", "microphone"]]
        .drop_duplicates()
        .sort_values(["speaker_playback", "microphone"])
        .reset_index(drop=True)
    )

    if len(condition_order) == 0:
        raise ValueError("No speaker/microphone conditions found in reverb data.")

    selected_rows = []

    for i, utterance_id in enumerate(selected_ids):
        group_utt = reverb_df[reverb_df["utterance_id"] == utterance_id].copy()

        if len(group_utt) == 0:
            raise ValueError(f"No reverb rows found for utterance_id: {utterance_id}")

        if BALANCE_REVERB_ACROSS_SPEAKER_MIC:
            target_condition = condition_order.iloc[i % len(condition_order)]
            target_speaker = target_condition["speaker_playback"]
            target_mic = target_condition["microphone"]

            candidate = group_utt[
                (group_utt["speaker_playback"] == target_speaker)
                & (group_utt["microphone"] == target_mic)
            ].copy()

            # If this utterance does not have the target condition, fall back to any available condition.
            if len(candidate) == 0:
                candidate = group_utt.copy()
        else:
            candidate = group_utt.copy()

        # Deterministic choice within condition.
        sort_cols = [c for c in ["timestamp", "speaker_playback", "microphone", "path_wav"] if c in candidate.columns]
        candidate = candidate.sort_values(sort_cols).reset_index(drop=True)

        selected_rows.append(candidate.iloc[0])

    selected_reverb = pd.DataFrame(selected_rows).reset_index(drop=True)

    return selected_reverb


def add_clean_conditions(clean_df, dictionary_name, dictionary_path):
    rows = []

    for _, row in clean_df.iterrows():
        rows.append({
            "utterance_id": row.get("utterance_id", ""),
            "input_condition": "clean",
            "dictionary_name": dictionary_name,
            "dictionary_path": dictionary_path,
            "input_path": row["path_wav"],
            "clean_reference_path": row["path_wav"],
            "speaker_playback": "",
            "microphone": "",
        })

    return rows


def add_reverb_conditions(reverb_df, dictionary_name, dictionary_path):
    rows = []

    for _, row in reverb_df.iterrows():
        rows.append({
            "utterance_id": row.get("utterance_id", ""),
            "input_condition": "natural_reverb",
            "dictionary_name": dictionary_name,
            "dictionary_path": dictionary_path,
            "input_path": row["path_wav"],
            "clean_reference_path": row.get("clean_path", ""),
            "speaker_playback": row.get("speaker_playback", ""),
            "microphone": row.get("microphone", ""),
        })

    return rows


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    clean_df = pd.read_csv(CLEAN_TEST_TSV, sep="\t")
    reverb_df = pd.read_csv(REVERB_TEST_TSV, sep="\t")

    require_columns(clean_df, ["utterance_id", "path_wav"], "Clean TSV")
    require_columns(reverb_df, ["utterance_id", "path_wav", "clean_path"], "Reverb TSV")

    clean_ids = set(clean_df["utterance_id"].dropna().astype(str))
    reverb_ids = set(reverb_df["utterance_id"].dropna().astype(str))
    common_ids = sorted(clean_ids & reverb_ids)

    print("Clean utterances available:", len(clean_ids))
    print("Reverb utterances available:", len(reverb_ids))
    print("Common utterances:", len(common_ids))

    if len(common_ids) < N_UTTERANCES:
        raise ValueError(
            f"Requested {N_UTTERANCES} utterances, but only {len(common_ids)} common utterances are available."
        )

    selected_ids = (
        pd.Series(common_ids)
        .sample(n=N_UTTERANCES, random_state=RANDOM_SEED)
        .sort_values()
        .tolist()
    )

    selected_ids_set = set(selected_ids)

    # --------------------------------------------------------
    # Select 100 clean utterances
    # --------------------------------------------------------
    clean_selected = clean_df[clean_df["utterance_id"].isin(selected_ids_set)].copy()
    clean_selected = clean_selected.sort_values("utterance_id").reset_index(drop=True)

    # Keep only one clean row per utterance, just in case
    clean_selected = clean_selected.drop_duplicates("utterance_id").reset_index(drop=True)

    # --------------------------------------------------------
    # Select 100 natural reverb recordings, one per utterance
    # --------------------------------------------------------
    reverb_selected = select_one_reverb_per_utterance_balanced(
        reverb_df=reverb_df,
        selected_ids=selected_ids,
        random_seed=RANDOM_SEED,
    )

    # --------------------------------------------------------
    # Save selected clean/reverb subsets
    # --------------------------------------------------------
    clean_selected.to_csv(OUTPUT_CLEAN_TSV, sep="\t", index=False)
    reverb_selected.to_csv(OUTPUT_REVERB_TSV, sep="\t", index=False)

    with open(OUTPUT_SELECTED_IDS, "w", encoding="utf-8") as f:
        for utterance_id in selected_ids:
            f.write(str(utterance_id) + "\n")

    # --------------------------------------------------------
    # Create RQ3 objective manifest
    # --------------------------------------------------------
    rows = []

    rows += add_clean_conditions(clean_selected, "D_clean", D_CLEAN_PATH)
    rows += add_clean_conditions(clean_selected, "D_reverb", D_REVERB_PATH)

    rows += add_reverb_conditions(reverb_selected, "D_clean", D_CLEAN_PATH)
    rows += add_reverb_conditions(reverb_selected, "D_reverb", D_REVERB_PATH)

    manifest = pd.DataFrame(rows)
    manifest.to_csv(OUTPUT_MANIFEST, index=False)

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------
    condition_counts = (
        reverb_selected
        .groupby(["speaker_playback", "microphone"])
        .size()
        .reset_index(name="count")
    )

    manifest_counts = manifest.groupby(["input_condition", "dictionary_name"]).size()

    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        f.write(f"Selected utterances: {len(selected_ids)}\n")
        f.write(f"Selected clean rows: {len(clean_selected)}\n")
        f.write(f"Selected natural reverb rows: {len(reverb_selected)}\n")
        f.write(f"Manifest rows: {len(manifest)}\n\n")

        f.write("Natural reverb speaker/microphone counts:\n")
        f.write(condition_counts.to_string(index=False))
        f.write("\n\n")

        f.write("Manifest counts:\n")
        f.write(manifest_counts.to_string())
        f.write("\n")

    print("\nSaved:")
    print(" ", OUTPUT_CLEAN_TSV)
    print(" ", OUTPUT_REVERB_TSV)
    print(" ", OUTPUT_MANIFEST)
    print(" ", OUTPUT_SELECTED_IDS)
    print(" ", OUTPUT_REPORT)

    print("\nSelected clean rows:", len(clean_selected))
    print("Selected natural reverb rows:", len(reverb_selected))
    print("Manifest rows:", len(manifest))

    print("\nNatural reverb speaker/microphone counts:")
    print(condition_counts)

    print("\nManifest counts:")
    print(manifest_counts)

    print("\nExample manifest rows:")
    print(manifest.head())



main()