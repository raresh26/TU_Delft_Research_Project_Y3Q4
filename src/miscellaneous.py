from pathlib import Path
import pandas as pd

def merge_rq2_parts(
    part1_csv,
    part2_csv,
    output_csv,
):
    part1_csv = Path(part1_csv)
    part2_csv = Path(part2_csv)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    df1 = pd.read_csv(part1_csv)
    df2 = pd.read_csv(part2_csv)

    print(df1["status"].value_counts())
    print(df2["status"].value_counts())

    print(df1.groupby(["input_condition", "dictionary_name"]).size())
    print(df2.groupby(["input_condition", "dictionary_name"]).size())

    print("Duplicate run_ids across parts:")
    print(len(set(df1["run_id"]) & set(df2["run_id"])))

    merged = pd.concat([df1, df2], ignore_index=True)

    if "run_id" in merged.columns:
        merged = merged.drop_duplicates(subset=["run_id"], keep="last")

    if "original_manifest_index" in merged.columns:
        merged = merged.sort_values("original_manifest_index")

    merged = merged.reset_index(drop=True)
    merged.to_csv(output_csv, index=False)

    print("Saved:", output_csv)
    print("Rows:", len(merged))
    print("\nStatus counts:")
    print(merged["status"].value_counts())
    print("\nStopped-by counts:")
    print(merged["stopped_by"].value_counts())
    print("\nCondition counts:")
    print(merged.groupby(["input_condition", "dictionary_name"]).size())

merge_rq2_parts(
    part1_csv="../csv_files/rq2_results/rq2_sparsity_results_100_part1_normal_mp_amp01_part1.csv",
    part2_csv="../csv_files/rq2_results/rq2_sparsity_results_100_part2_normal_mp_amp01_part2.csv",
    output_csv="../csv_files/rq2_results/rq2_sparsity_results_100_normal_mp_amp01.csv",
)