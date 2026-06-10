from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.optimize import linear_sum_assignment

from rp_efficient_auditory_coding_reverberation.first_steps import setup_methods as sm


# ============================================================
# CONFIGURATION — CHANGE THESE PATHS
# ============================================================

FS = 16000

CLEAN_KERNELS_PATH = Path(
    "../../trained_kernels/RQ1/Results_TIMIT_clean_matched_1000/kernels_it6000.jld2"
)

REVERB_KERNELS_PATH = Path(
    "../../trained_kernels/RQ1/Results_TIMIT_reverb_matched_1000/kernels_it6000.jld2"
)

OUTPUT_DIR = Path("../../plots/rq1_kernel_comparison_matched_test")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FEATURE COMPUTATION
# ============================================================

def spectral_features(kernel, fs=16000, worN=4096):
    """
    Compute frequency-domain features of one kernel.

    Returns:
        centroid_hz: magnitude-weighted average frequency
        spread_hz: magnitude-weighted frequency spread around centroid
        peak_hz: frequency with maximum magnitude response
    """
    w, h = signal.freqz(kernel, worN=worN, fs=fs)
    mag = np.abs(h)

    if np.sum(mag) < 1e-12:
        return 0.0, 0.0, 0.0

    centroid = np.sum(w * mag) / np.sum(mag)
    spread = np.sqrt(np.sum(((w - centroid) ** 2) * mag) / np.sum(mag))
    peak = w[np.argmax(mag)]

    return float(centroid), float(spread), float(peak)


def dictionary_features(dictionary, name, fs=16000):
    """
    Compute duration and spectral features for every kernel in a dictionary.
    """
    rows = []

    for i, kernel_obj in enumerate(dictionary):
        k = np.asarray(kernel_obj.kernel, dtype=float)

        centroid, spread, peak = spectral_features(k, fs=fs)

        rows.append({
            "dictionary": name,
            "kernel_index": i,
            "length_samples": len(k),
            "duration_ms": len(k) / fs * 1000,
            "spectral_centroid_hz": centroid,
            "spectral_spread_hz": spread,
            "peak_frequency_hz": peak,
            "energy": float(np.sum(k ** 2)),
        })

    return pd.DataFrame(rows)


# ============================================================
# SIMILARITY COMPUTATION
# ============================================================

def normalized_max_cross_correlation(a, b):
    """
    Compute maximum absolute normalized cross-correlation between two kernels.

    This allows small time shifts between kernels and ignores sign inversion
    by taking the absolute value.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm < 1e-12:
        return 0.0

    corr = signal.correlate(a, b, mode="full")
    return float(np.max(np.abs(corr)) / norm)


def dictionary_similarity_matrix(dictionary_a, dictionary_b):
    """
    Compute all pairwise similarities between two dictionaries.
    Rows correspond to dictionary_a, columns to dictionary_b.
    """
    sim = np.zeros((len(dictionary_a), len(dictionary_b)))

    for i, ka in enumerate(dictionary_a):
        for j, kb in enumerate(dictionary_b):
            sim[i, j] = normalized_max_cross_correlation(
                ka.kernel,
                kb.kernel,
            )

    return sim


def similarity_summary(sim_matrix):
    """
    Compute best-match and one-to-one matching summaries.
    """
    best_reverb_for_each_clean = sim_matrix.max(axis=1)
    best_clean_for_each_reverb = sim_matrix.max(axis=0)

    # Hungarian assignment finds a one-to-one matching.
    # We minimize cost = 1 - similarity.
    row_ind, col_ind = linear_sum_assignment(1.0 - sim_matrix)
    one_to_one_values = sim_matrix[row_ind, col_ind]

    summary = {
        "mean_best_reverb_for_each_clean": float(np.mean(best_reverb_for_each_clean)),
        "std_best_reverb_for_each_clean": float(np.std(best_reverb_for_each_clean)),
        "mean_best_clean_for_each_reverb": float(np.mean(best_clean_for_each_reverb)),
        "std_best_clean_for_each_reverb": float(np.std(best_clean_for_each_reverb)),
        "mean_one_to_one_similarity": float(np.mean(one_to_one_values)),
        "std_one_to_one_similarity": float(np.std(one_to_one_values)),
        "min_one_to_one_similarity": float(np.min(one_to_one_values)),
        "max_one_to_one_similarity": float(np.max(one_to_one_values)),
    }

    assignment_df = pd.DataFrame({
        "clean_kernel_index": row_ind,
        "matched_reverb_kernel_index": col_ind,
        "similarity": one_to_one_values,
    })

    return summary, assignment_df


# ============================================================
# PLOTTING
# ============================================================

def plot_dictionary_grid(dictionary, title, output_path, fs=16000):
    """
    Plot all kernels in a 4x8 grid.
    """
    n = len(dictionary)
    nrows = 4
    ncols = 8

    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 6))
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        if i < n:
            k = dictionary[i].kernel
            t_ms = (np.arange(len(k)) * 1000) / fs

            ax.plot(t_ms, k)
            ax.text(
                0.5,
                0.85,
                f"{len(k) / fs * 1000:.1f} ms",
                fontsize=7,
                transform=ax.transAxes,
                ha="center",
            )
        ax.axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_centroid_spread(features_df, output_path):
    """
    Plot spectral centroid vs spectral spread for clean and reverb dictionaries.
    """
    fig, ax = plt.subplots(figsize=(6, 4))

    for name, group in features_df.groupby("dictionary"):
        ax.scatter(
            group["spectral_centroid_hz"],
            group["spectral_spread_hz"],
            label=name,
            alpha=0.8,
        )

    ax.set_xlabel("Spectral centroid (Hz)")
    ax.set_ylabel("Spectral spread (Hz)")
    ax.set_title("Kernel spectral centroid vs spectral spread")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_duration_histogram(features_df, output_path):
    """
    Plot histogram of kernel durations.
    """
    fig, ax = plt.subplots(figsize=(6, 4))

    for name, group in features_df.groupby("dictionary"):
        ax.hist(
            group["duration_ms"],
            bins=10,
            alpha=0.5,
            label=name,
        )

    ax.set_xlabel("Kernel duration (ms)")
    ax.set_ylabel("Count")
    ax.set_title("Kernel duration distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_similarity_heatmap(sim_matrix, output_path):
    """
    Plot clean-vs-reverb dictionary similarity matrix.
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(sim_matrix, aspect="auto", origin="lower", vmin=0, vmax=1)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Max normalized cross-correlation")

    ax.set_xlabel("Reverberant-trained kernel index")
    ax.set_ylabel("Clean-trained kernel index")
    ax.set_title("Clean vs reverberant dictionary similarity")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    print("Loading dictionaries...")

    # Sorting by centroid makes visual comparison easier.
    D_clean = sm.create_dictionary_from_JLD2(
        CLEAN_KERNELS_PATH,
        sorting="centroid_frequency",
    )

    D_reverb = sm.create_dictionary_from_JLD2(
        REVERB_KERNELS_PATH,
        sorting="centroid_frequency",
    )

    print(f"Loaded {len(D_clean)} clean kernels")
    print(f"Loaded {len(D_reverb)} reverberant kernels")

    # ----------------------------
    # 1. Plot dictionaries
    # ----------------------------

    plot_dictionary_grid(
        D_clean,
        title="Clean-trained auditory kernels",
        output_path="../../plots/rq1_kernel_comparison_matched_test/dictionary_clean.png",
        fs=FS,
    )

    plot_dictionary_grid(
        D_reverb,
        title="Reverberation-trained auditory kernels",
        output_path="../../plots/rq1_kernel_comparison_matched_test/dictionary_reverb.png",
        fs=FS,
    )

    # ----------------------------
    # 2. Compute kernel features
    # ----------------------------

    clean_features = dictionary_features(D_clean, "D_clean", fs=FS)
    reverb_features = dictionary_features(D_reverb, "D_reverb", fs=FS)

    features_df = pd.concat([clean_features, reverb_features], ignore_index=True)
    features_df.to_csv(OUTPUT_DIR / "kernel_features.csv", index=False)

    feature_summary = (
        features_df
        .groupby("dictionary")
        .agg({
            "length_samples": ["mean", "std", "min", "max"],
            "duration_ms": ["mean", "std", "min", "max"],
            "spectral_centroid_hz": ["mean", "std", "min", "max"],
            "spectral_spread_hz": ["mean", "std", "min", "max"],
            "peak_frequency_hz": ["mean", "std", "min", "max"],
        })
    )

    feature_summary.to_csv(OUTPUT_DIR / "kernel_feature_summary.csv")

    plot_centroid_spread(
        features_df,
        OUTPUT_DIR / "centroid_vs_spread.png",
    )

    plot_duration_histogram(
        features_df,
        OUTPUT_DIR / "duration_histogram.png",
    )

    # ----------------------------
    # 3. Compute dictionary similarity
    # ----------------------------

    sim_matrix = dictionary_similarity_matrix(D_clean, D_reverb)

    pd.DataFrame(sim_matrix).to_csv(
        OUTPUT_DIR / "dictionary_similarity_matrix.csv",
        index=False,
    )

    plot_similarity_heatmap(
        sim_matrix,
        OUTPUT_DIR / "dictionary_similarity_heatmap.png",
    )

    sim_summary, assignment_df = similarity_summary(sim_matrix)

    pd.DataFrame([sim_summary]).to_csv(
        OUTPUT_DIR / "dictionary_similarity_summary.csv",
        index=False,
    )

    assignment_df.to_csv(
        OUTPUT_DIR / "dictionary_one_to_one_matches.csv",
        index=False,
    )

    # ----------------------------
    # 4. Print useful summaries
    # ----------------------------

    print("\nFeature summary:")
    print(feature_summary.round(2))

    print("\nSimilarity summary:")
    for k, v in sim_summary.items():
        print(f"{k}: {v:.3f}")

    print("\nSaved all RQ1 outputs to:")
    print(OUTPUT_DIR.resolve())


main()