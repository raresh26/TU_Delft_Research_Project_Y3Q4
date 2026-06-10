from pathlib import Path
import pandas as pd


# ============================================================
# CHANGE THESE PATHS
# ============================================================

CLEAN_TEST_TSV = "../../csv_files/rq2_test/rq2_clean_test_5.tsv"
REVERB_TEST_TSV = "../../csv_files/rq2_test/rq2_natural_reverb_test_5_preprocessed.tsv"

D_CLEAN_PATH = "../../trained_kernels/RQ1/Results_TIMIT_clean_matched_1000/kernels_it6000.jld2"
D_REVERB_PATH = "../../trained_kernels/RQ1/Results_TIMIT_reverb_matched_1000/kernels_it6000.jld2"

OUTPUT_MANIFEST = "../../csv_files/rq2_test/rq2_manifest_5.csv"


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


def main():
    clean_df = pd.read_csv(CLEAN_TEST_TSV, sep="\t")
    reverb_df = pd.read_csv(REVERB_TEST_TSV, sep="\t")

    rows = []

    rows += add_clean_conditions(clean_df, "D_clean", D_CLEAN_PATH)
    rows += add_clean_conditions(clean_df, "D_reverb", D_REVERB_PATH)

    rows += add_reverb_conditions(reverb_df, "D_clean", D_CLEAN_PATH)
    rows += add_reverb_conditions(reverb_df, "D_reverb", D_REVERB_PATH)

    manifest = pd.DataFrame(rows)

    output_path = Path(OUTPUT_MANIFEST)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    manifest.to_csv(output_path, index=False)

    print("Saved:", output_path)
    print("Rows:", len(manifest))
    print()
    print(manifest.groupby(["input_condition", "dictionary_name"]).size())
    print()
    print(manifest.head())


main()