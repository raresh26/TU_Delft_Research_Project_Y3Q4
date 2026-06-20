from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, wilcoxon


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_CSV = "../../csv_files/rq3_subjective/mushra.csv"
OUTPUT_DIR = Path("../../plots/rq3_subjective")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITION_ORDER = [
    "reference",
    "recorded_reverb",
    "clean_D_clean",
    "clean_D_reverb",
    "natural_reverb_D_clean",
    "natural_reverb_D_reverb",
]

CONDITION_LABELS = {
    "reference": "Clean reference",
    "recorded_reverb": "Recorded reverb",
    "clean_D_clean": r"Clean + $D_{\mathrm{clean}}$",
    "clean_D_reverb": r"Clean + $D_{\mathrm{reverb}}$",
    "natural_reverb_D_clean": r"Reverb + $D_{\mathrm{clean}}$",
    "natural_reverb_D_reverb": r"Reverb + $D_{\mathrm{reverb}}$",
}

# Planned comparisons that directly answer RQ3
PLANNED_COMPARISONS = [
    ("clean_D_clean", "clean_D_reverb"),
    ("natural_reverb_D_clean", "natural_reverb_D_reverb"),
    ("recorded_reverb", "natural_reverb_D_clean"),
    ("recorded_reverb", "natural_reverb_D_reverb"),
]


# ============================================================
# HELPERS
# ============================================================

def extract_number(x):
    """Extract participant/trial number from strings such as 'Participant 1' or 'trial16'."""
    extracted = pd.Series(x).astype(str).str.extract(r"(\d+)")[0]
    return extracted.astype(int)


def holm_correction(p_values):
    """
    Holm-Bonferroni correction.
    Returns adjusted p-values in original order.
    """
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)

    order = np.argsort(p_values)
    adjusted = np.empty(m)
    previous = 0.0

    for rank, idx in enumerate(order):
        value = (m - rank) * p_values[idx]
        value = max(value, previous)
        adjusted[idx] = min(value, 1.0)
        previous = adjusted[idx]

    return adjusted


def paired_wilcoxon_table(participant_means, pairs):
    rows = []

    for cond_a, cond_b in pairs:
        a = participant_means[cond_a]
        b = participant_means[cond_b]
        diff = b - a

        stat, p = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")

        rows.append({
            "condition_A": cond_a,
            "condition_B": cond_b,
            "label_A": CONDITION_LABELS[cond_a],
            "label_B": CONDITION_LABELS[cond_b],
            "mean_A": a.mean(),
            "mean_B": b.mean(),
            "mean_difference_B_minus_A": diff.mean(),
            "median_difference_B_minus_A": diff.median(),
            "std_difference": diff.std(),
            "n_participants": len(diff),
            "wilcoxon_statistic": stat,
            "p_uncorrected": p,
        })

    out = pd.DataFrame(rows)
    out["p_holm"] = holm_correction(out["p_uncorrected"].values)

    return out


# ============================================================
# LOAD AND CLEAN DATA
# ============================================================

df = pd.read_csv(INPUT_CSV)

required_cols = {
    "number",
    "trial_id",
    "rating_stimulus",
    "rating_score",
}

missing = required_cols - set(df.columns)
if missing:
    raise KeyError(f"Missing required columns: {missing}")

df["participant"] = extract_number(df["number"])
df["trial"] = extract_number(df["trial_id"])
df["rating_score"] = pd.to_numeric(df["rating_score"], errors="coerce")

df = df[df["rating_stimulus"].isin(CONDITION_ORDER)].copy()
df = df.dropna(subset=["rating_score"]).copy()

# ============================================================
# BASIC SANITY CHECKS
# ============================================================

n_participants = df["participant"].nunique()
n_trials = df["trial"].nunique()
n_rows = len(df)

print("\n====================")
print("BASIC DATA CHECK")
print("====================")
print("Rows:", n_rows)
print("Participants:", n_participants)
print("Trials:", n_trials)
print("Stimuli:", df["rating_stimulus"].nunique())

print("\nRows per participant:")
print(df.groupby("participant").size())

print("\nRows per stimulus:")
print(df.groupby("rating_stimulus").size().loc[CONDITION_ORDER])

# Check each participant-trial has 6 ratings
trial_counts = (
    df.groupby(["participant", "trial"])
    .size()
    .reset_index(name="n_ratings")
)

bad_trials = trial_counts[trial_counts["n_ratings"] != 6]

if len(bad_trials) == 0:
    print("\nAll participant-trial combinations have exactly 6 ratings.")
else:
    print("\nWARNING: Some participant-trial combinations do not have 6 ratings:")
    print(bad_trials)

# Save cleaned long file
cleaned_path = OUTPUT_DIR / "rq3_subjective_cleaned_long.csv"
df.to_csv(cleaned_path, index=False)
print("\nSaved cleaned data:", cleaned_path)


# ============================================================
# SUMMARY 1: ALL RATINGS
# This treats all participant-trial ratings as observations.
# Useful descriptively, but not ideal for significance testing.
# ============================================================

summary_all = (
    df.groupby("rating_stimulus")["rating_score"]
    .agg(["count", "mean", "std", "median"])
    .reindex(CONDITION_ORDER)
)

summary_all["sem"] = summary_all["std"] / np.sqrt(summary_all["count"])
summary_all["ci95"] = 1.96 * summary_all["sem"]
summary_all["label"] = [CONDITION_LABELS[c] for c in summary_all.index]

summary_all_path = OUTPUT_DIR / "rq3_subjective_summary_all_ratings.csv"
summary_all.to_csv(summary_all_path)

print("\n====================")
print("SUMMARY OVER ALL RATINGS")
print("====================")
print(summary_all)
print("Saved:", summary_all_path)


# ============================================================
# SUMMARY 2: PARTICIPANT-LEVEL MEANS
# This is the better table for statistical analysis.
# Each participant contributes one mean score per condition.
# ============================================================

participant_means = (
    df.groupby(["participant", "rating_stimulus"])["rating_score"]
    .mean()
    .unstack()
    .reindex(columns=CONDITION_ORDER)
)

participant_means_path = OUTPUT_DIR / "rq3_subjective_participant_means.csv"
participant_means.to_csv(participant_means_path)

summary_participant = pd.DataFrame({
    "condition": CONDITION_ORDER,
    "label": [CONDITION_LABELS[c] for c in CONDITION_ORDER],
    "n_participants": n_participants,
    "mean": participant_means.mean(axis=0).values,
    "std_between_participants": participant_means.std(axis=0).values,
    "median": participant_means.median(axis=0).values,
})

summary_participant["sem"] = (
    summary_participant["std_between_participants"]
    / np.sqrt(summary_participant["n_participants"])
)
summary_participant["ci95"] = 1.96 * summary_participant["sem"]

summary_participant_path = OUTPUT_DIR / "rq3_subjective_summary_participant_means.csv"
summary_participant.to_csv(summary_participant_path, index=False)

print("\n====================")
print("PARTICIPANT-LEVEL SUMMARY")
print("====================")
print(summary_participant)
print("Saved:", summary_participant_path)


# ============================================================
# STATISTICAL TESTS
# ============================================================

# Overall repeated-measures non-parametric test across all 6 conditions
friedman_result = friedmanchisquare(
    *[participant_means[c] for c in CONDITION_ORDER]
)

print("\n====================")
print("FRIEDMAN TEST ACROSS ALL CONDITIONS")
print("====================")
print("Statistic:", friedman_result.statistic)
print("p-value:", friedman_result.pvalue)

# Planned pairwise comparisons
planned_stats = paired_wilcoxon_table(participant_means, PLANNED_COMPARISONS)
planned_stats_path = OUTPUT_DIR / "rq3_subjective_planned_wilcoxon_tests.csv"
planned_stats.to_csv(planned_stats_path, index=False)

print("\n====================")
print("PLANNED PAIRED COMPARISONS")
print("====================")
print(planned_stats)
print("Saved:", planned_stats_path)

# Optional: all pairwise comparisons, for appendix/debugging only
all_pairs = list(combinations(CONDITION_ORDER, 2))
all_pairwise_stats = paired_wilcoxon_table(participant_means, all_pairs)
all_pairwise_stats_path = OUTPUT_DIR / "rq3_subjective_all_pairwise_wilcoxon_tests.csv"
all_pairwise_stats.to_csv(all_pairwise_stats_path, index=False)

print("\nSaved all pairwise tests:", all_pairwise_stats_path)


# ============================================================
# PLOT 1: BOXPLOT OF ALL RATINGS
# Good main figure candidate.
# ============================================================

fig, ax = plt.subplots(figsize=(8.0, 4.2))

data = [
    df.loc[df["rating_stimulus"] == cond, "rating_score"].values
    for cond in CONDITION_ORDER
]

labels = [CONDITION_LABELS[c] for c in CONDITION_ORDER]

ax.boxplot(
    data,
    labels=labels,
    showfliers=False,
)

ax.set_ylabel("Subjective quality rating")
ax.set_ylim(0, 105)
ax.set_title("Subjective reconstruction quality ratings")
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

boxplot_png = OUTPUT_DIR / "fig_rq3_subjective_scores_boxplot.png"
boxplot_pdf = OUTPUT_DIR / "fig_rq3_subjective_scores_boxplot.pdf"

fig.savefig(boxplot_png, dpi=300, bbox_inches="tight")
fig.savefig(boxplot_pdf, bbox_inches="tight")
plt.close(fig)

print("\nSaved boxplot:")
print(boxplot_png)
print(boxplot_pdf)


# ============================================================
# PLOT 2: PARTICIPANT-MEAN ERROR BAR PLOT
# Better for reporting mean ± 95% CI per condition.
# ============================================================

fig, ax = plt.subplots(figsize=(8.0, 4.2))

x = np.arange(len(CONDITION_ORDER))
means = summary_participant["mean"].values
ci95 = summary_participant["ci95"].values

ax.errorbar(
    x,
    means,
    yerr=ci95,
    fmt="o",
    capsize=5,
)

ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=25, ha="right")
ax.set_ylabel("Mean subjective quality rating")
ax.set_ylim(0, 105)
ax.set_title("Participant-mean subjective quality ratings")
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

mean_plot_png = OUTPUT_DIR / "fig_rq3_subjective_participant_mean_scores.png"
mean_plot_pdf = OUTPUT_DIR / "fig_rq3_subjective_participant_mean_scores.pdf"

fig.savefig(mean_plot_png, dpi=300, bbox_inches="tight")
fig.savefig(mean_plot_pdf, bbox_inches="tight")
plt.close(fig)

print("\nSaved participant-mean plot:")
print(mean_plot_png)
print(mean_plot_pdf)


# ============================================================
# PLOT 3: TRIAL-LEVEL SUMMARY
# Useful for appendix or checking if some utterances behave strangely.
# ============================================================

trial_summary = (
    df.groupby(["trial", "rating_stimulus"])["rating_score"]
    .agg(["mean", "std", "median", "count"])
    .reset_index()
)

trial_summary_path = OUTPUT_DIR / "rq3_subjective_trial_level_summary.csv"
trial_summary.to_csv(trial_summary_path, index=False)

print("\nSaved trial-level summary:", trial_summary_path)


print("\nDone.")