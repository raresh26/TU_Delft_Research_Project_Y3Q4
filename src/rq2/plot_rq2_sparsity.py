from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def make_condition_label(row):
    if row["input_condition"] == "clean" and row["dictionary_name"] == "D_clean":
        return r"Clean + $D_{\mathrm{clean}}$"
    if row["input_condition"] == "clean" and row["dictionary_name"] == "D_reverb":
        return r"Clean + $D_{\mathrm{reverb}}$"
    if row["input_condition"] == "natural_reverb" and row["dictionary_name"] == "D_clean":
        return r"Reverb + $D_{\mathrm{clean}}$"
    if row["input_condition"] == "natural_reverb" and row["dictionary_name"] == "D_reverb":
        return r"Reverb + $D_{\mathrm{reverb}}$"

    return f"{row['input_condition']} + {row['dictionary_name']}"


def plot_rq2_sparsity(
    results_csv,
    output_dir,
    show_plots=False,
):
    results_csv = Path(results_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not results_csv.exists():
        raise FileNotFoundError(f"Results CSV not found: {results_csv}")

    df = pd.read_csv(results_csv)

    if "status" in df.columns:
        df = df[df["status"] == "ok"].copy()

    if len(df) == 0:
        raise ValueError("No successful rows found in results CSV.")

    df["condition_label"] = df.apply(make_condition_label, axis=1)

    order = [
        r"Clean + $D_{\mathrm{clean}}$",
        r"Clean + $D_{\mathrm{reverb}}$",
        r"Reverb + $D_{\mathrm{clean}}$",
        r"Reverb + $D_{\mathrm{reverb}}$",
    ]

    existing_order = [label for label in order if label in set(df["condition_label"])]

    # ============================================================
    # Summary table
    # ============================================================

    summary = (
        df.groupby(["input_condition", "dictionary_name", "condition_label"])
        .agg(
            n=("activations_per_second", "count"),
            mean_activations_per_second=("activations_per_second", "mean"),
            std_activations_per_second=("activations_per_second", "std"),
            median_activations_per_second=("activations_per_second", "median"),
            mean_num_activations=("num_activations", "mean"),
            std_num_activations=("num_activations", "std"),
            mean_duration_sec=("duration_sec", "mean"),
            std_duration_sec=("duration_sec", "std"),
            mean_srr_db=("srr_db", "mean"),
            std_srr_db=("srr_db", "std"),
            median_srr_db=("srr_db", "median"),
            abs_amplitude_fraction=("stopped_by", lambda x: np.mean(x == "abs_amplitude")),
        )
        .reset_index()
    )

    summary_path = output_dir / "table_rq2_sparsity_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\nSummary:")
    print(summary)
    print(f"\nSaved summary to: {summary_path}")

    # ============================================================
    # Boxplot: activations per second
    # ============================================================

    data = [
        df.loc[df["condition_label"] == label, "activations_per_second"].dropna().values
        for label in existing_order
    ]

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.boxplot(data, labels=existing_order, showfliers=False)
    ax.set_ylabel("Activations per second")
    ax.set_title("RQ2: Sparsity under fixed Matching Pursuit settings")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    fig_path = output_dir / "fig_rq2_activations_per_second_boxplot.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")

    boxplot_pdf_path = output_dir / "fig_rq2_activations_per_second_boxplot.pdf"
    fig.savefig(boxplot_pdf_path, bbox_inches="tight")

    if show_plots:
        plt.show()

    plt.close(fig)
    print(f"Saved boxplot to: {fig_path}")
    print(f"Saved boxplot to: {boxplot_pdf_path}")

    # ============================================================
    # Scatter plots: SRR vs activations/sec, split by input condition
    # ============================================================

    markers = {
        r"Clean + $D_{\mathrm{clean}}$": "o",
        r"Clean + $D_{\mathrm{reverb}}$": "s",
        r"Reverb + $D_{\mathrm{clean}}$": "^",
        r"Reverb + $D_{\mathrm{reverb}}$": "D",
    }

    # Colorblind-friendly palette. Marker shapes also distinguish conditions
    # when printed in grayscale.
    colors = {
        r"Clean + $D_{\mathrm{clean}}$": "#0072B2",
        r"Clean + $D_{\mathrm{reverb}}$": "#E69F00",
        r"Reverb + $D_{\mathrm{clean}}$": "#009E73",
        r"Reverb + $D_{\mathrm{reverb}}$": "#CC79A7",
    }

    # Use shared axis limits so the two plots are directly comparable.
    x_min = df["activations_per_second"].min()
    x_max = df["activations_per_second"].max()
    y_min = df["srr_db"].min()
    y_max = df["srr_db"].max()

    x_margin = 0.05 * (x_max - x_min)
    y_margin = 0.08 * (y_max - y_min)

    shared_xlim = (x_min - x_margin, x_max + x_margin)
    shared_ylim = (y_min - y_margin, y_max + y_margin)

    def plot_srr_vs_activation_group(group_labels, title, filename_stem):
        group_labels = [label for label in group_labels if label in set(df["condition_label"])]

        if len(group_labels) == 0:
            print(f"No data found for {filename_stem}; skipping plot.")
            return

        fig, ax = plt.subplots(figsize=(5.8, 4.0))

        for label in group_labels:
            sub = df[df["condition_label"] == label]

            ax.scatter(
                sub["activations_per_second"],
                sub["srr_db"],
                alpha=0.70,
                label=label,
                s=34,
                marker=markers[label],
                color=colors[label],
                edgecolors="black",
                linewidths=0.35,
            )

        ax.set_xlabel("Activations per second", fontsize=11)
        ax.set_ylabel("SRR (dB)", fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.set_xlim(shared_xlim)
        ax.set_ylim(shared_ylim)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8, frameon=True)
        ax.tick_params(axis="both", labelsize=10)

        plt.tight_layout()

        png_path = output_dir / f"{filename_stem}.png"
        pdf_path = output_dir / f"{filename_stem}.pdf"

        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")

        if show_plots:
            plt.show()

        plt.close(fig)

        print(f"Saved scatter plot to: {png_path}")
        print(f"Saved scatter plot to: {pdf_path}")

    clean_group = [
        r"Clean + $D_{\mathrm{clean}}$",
        r"Clean + $D_{\mathrm{reverb}}$",
    ]

    reverb_group = [
        r"Reverb + $D_{\mathrm{clean}}$",
        r"Reverb + $D_{\mathrm{reverb}}$",
    ]

    plot_srr_vs_activation_group(
        group_labels=clean_group,
        title="RQ2: SRR versus sparsity for clean speech",
        filename_stem="fig_rq2_srr_vs_activations_clean_input",
    )

    plot_srr_vs_activation_group(
        group_labels=reverb_group,
        title="RQ2: SRR versus sparsity for reverberant speech",
        filename_stem="fig_rq2_srr_vs_activations_reverb_input",
    )

    # ============================================================
    # LaTeX table helper
    # ============================================================

    latex_rows = []

    for label in existing_order:
        sub = summary[summary["condition_label"] == label]

        if len(sub) == 0:
            continue

        row = sub.iloc[0]

        latex_rows.append({
            "Condition": label,
            "Activations/s": (
                f"{row['mean_activations_per_second']:.1f} "
                f"$\\pm$ {row['std_activations_per_second']:.1f}"
            ),
            "SRR (dB)": (
                f"{row['mean_srr_db']:.2f} "
                f"$\\pm$ {row['std_srr_db']:.2f}"
            ),
            "N": int(row["n"]),
        })

    latex_df = pd.DataFrame(latex_rows)

    latex_path = output_dir / "table_rq2_sparsity_latex.txt"

    with open(latex_path, "w", encoding="utf-8") as f:
        f.write(latex_df.to_latex(index=False, escape=False))

    print(f"Saved LaTeX helper table to: {latex_path}")

    compact_path = output_dir / "table_rq2_sparsity_compact.csv"
    latex_df.to_csv(compact_path, index=False)

    print(f"Saved compact table to: {compact_path}")

    return summary


def main(
    run_name="100_normal_mp_amp01",
    show_plots=False,
):
    results_csv = f"../../csv_files/rq2_results/rq2_sparsity_results_{run_name}.csv"
    output_dir = f"../../plots/rq2_test_{run_name}"

    plot_rq2_sparsity(
        results_csv=results_csv,
        output_dir=output_dir,
        show_plots=show_plots,
    )


main(
    run_name="100_normal_mp_amp01",
    show_plots=True,
)