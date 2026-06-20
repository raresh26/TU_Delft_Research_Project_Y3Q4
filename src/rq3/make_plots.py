import os
import pandas as pd
import matplotlib.pyplot as plt

# Input CSV
csv_path = "../../csv_files/rq3_objective/results/rq3_objective_metrics_summary_100_fixed_650_kps.csv"

# Output folder
out_dir = "../../plots/rq3_objective"
os.makedirs(out_dir, exist_ok=True)

df = pd.read_csv(csv_path)

# Keep only reconstructed signals, not input baselines
df = df[df["metric_row_type"] == "reconstruction"].copy()

# Desired order on x-axis
condition_order = [
    "clean + D_clean",
    "clean + D_reverb",
    "natural_reverb + D_clean",
    "natural_reverb + D_reverb",
    "artificial_reverb + D_clean",
    "artificial_reverb + D_reverb",
]

# Nice display labels
label_map = {
    "clean + D_clean": r"Clean + $D_{clean}$",
    "clean + D_reverb": r"Clean + $D_{reverb}$",
    "natural_reverb + D_clean": r"Natural + $D_{clean}$",
    "natural_reverb + D_reverb": r"Natural + $D_{reverb}$",
    "artificial_reverb + D_clean": r"Artificial + $D_{clean}$",
    "artificial_reverb + D_reverb": r"Artificial + $D_{reverb}$",
}

df["condition"] = pd.Categorical(df["condition"], categories=condition_order, ordered=True)
df = df.sort_values("condition")

def make_metric_plot(mean_col, std_col, ylabel, title, filename):
    labels = [label_map[c] for c in df["condition"]]
    means = df[mean_col].to_numpy()
    stds = df[std_col].to_numpy()

    plt.figure(figsize=(12, 5))
    plt.bar(range(len(means)), means, yerr=stds, capsize=5)
    plt.xticks(range(len(labels)), labels, rotation=25, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    out_path = os.path.join(out_dir, filename)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

make_metric_plot(
    mean_col="srr_mean",
    std_col="srr_std",
    ylabel="SRR (dB)",
    title="Objective reconstruction accuracy",
    filename="fig_rq3_objective_srr.png",
)

make_metric_plot(
    mean_col="stoi_mean",
    std_col="stoi_std",
    ylabel="STOI",
    title="Objective intelligibility",
    filename="fig_rq3_objective_stoi.png",
)

make_metric_plot(
    mean_col="pesq_mean",
    std_col="pesq_std",
    ylabel="PESQ",
    title="Objective perceptual quality",
    filename="fig_rq3_objective_pesq.png",
)