"""Plot and tabulate the artifact ablation: paired deltas against the keep-all baseline, heatmaps per
arm, and how much of the training text each arm removed.

Run with: uv run python -m spam_classifier.run_ablation_plots
(after run_experiments --artifact-ablation has written the raw and summary CSVs)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from .evaluation.report import (ALL_CORPORA_SCENARIO, CORPORA, METRIC_LABELS, POOLED_COLOR, SINGLE_COLOR,
                                TRAINING_CORPORA, plot_cross_corpus_heatmap, scenario_label)
from .run_plots import SINGLE_CORPUS_SCENARIOS, load_raw, load_summary

ABLATION_DIR = Path("docs/experiment_results/artifact_ablation")
MODELS = {"naive_bayes": "naive_bayes_keep_all", "word_scores": "word_scores"}  # model -> baseline detector
MODEL_LABELS = {"naive_bayes": "Naive Bayes", "word_scores": "Word-score filter"}
ARMS = ["no_artifacts", "random_control"]
ARM_LABELS = {"no_artifacts": "Artifacts removed", "random_control": "Random control removed"}
ARM_COLORS = {"no_artifacts": SINGLE_COLOR, "random_control": POOLED_COLOR}
METRICS = ["fpr", "f1", "recall"]
LOWER_IS_BETTER = {"fpr"}
TEST_TO_CORPUS = {test: key for key, _, test in CORPORA}
CORPUS_LABELS = {test: label for _, label, test in CORPORA}
HEATMAP_DETECTORS = list(MODELS.values()) + [f"{m}_{arm}" for m in MODELS for arm in ARMS]
STATS_COLUMNS = ["n_removed_vocab", "n_control_vocab", "shortfall", "artifact_occurrence_share",
                 "control_occurrence_share"]


def paired_deltas(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per (scenario, test_set, model, arm, metric), paired by seed. raw is the concatenated
    results_<scenario>.csv files with a "scenario" column. Columns: baseline_mean, arm_mean, delta_mean and
    delta_std (arm - baseline, std over seeds with ddof=1), artifact_minus_control_mean/_std (no_artifacts -
    random_control, per seed), n_seeds and same_corpus (the test corpus is one of the scenario's training corpora).
    """
    rows = []
    for (scenario, test_set), group in raw.groupby(["scenario", "test_set"]):
        by_detector = {name: g.set_index("seed") for name, g in group.groupby("detector_name")}
        same_corpus = TEST_TO_CORPUS[test_set] in TRAINING_CORPORA[scenario]
        for model, baseline in MODELS.items():
            if baseline not in by_detector or any(f"{model}_{arm}" not in by_detector for arm in ARMS):
                continue
            for metric in METRICS:
                base = by_detector[baseline][metric]
                arm_values = {arm: by_detector[f"{model}_{arm}"][metric] for arm in ARMS}
                artifact_minus_control = arm_values["no_artifacts"] - arm_values["random_control"]
                for arm in ARMS:
                    delta = arm_values[arm] - base
                    rows.append({"scenario": scenario, "test_set": test_set, "model": model, "arm": arm,
                                 "metric": metric, "same_corpus": same_corpus, "n_seeds": len(delta),
                                 "baseline_mean": base.mean(), "arm_mean": arm_values[arm].mean(),
                                 "delta_mean": delta.mean(), "delta_std": delta.std(ddof=1),
                                 "artifact_minus_control_mean": artifact_minus_control.mean(),
                                 "artifact_minus_control_std": artifact_minus_control.std(ddof=1)})
    return pd.DataFrame(rows, columns=["scenario", "test_set", "model", "arm", "metric", "same_corpus", "n_seeds",
                                       "baseline_mean", "arm_mean", "delta_mean", "delta_std",
                                       "artifact_minus_control_mean", "artifact_minus_control_std"])


def plot_delta_readout(deltas: pd.DataFrame, metric: str):
    """Bars of the change from the keep-all baseline (mean, error bar = std over seeds) for the artifact drop
    and the random control, one panel row per model. The 9 train->test pairs of the single-corpus scenarios
    are grouped by training corpus; hatched bars are the 3 same-corpus pairs (tested on the 20% split)."""
    df = deltas[(deltas["metric"] == metric) & deltas["scenario"].isin(SINGLE_CORPUS_SCENARIOS)]
    pairs = [(train, test) for train in SINGLE_CORPUS_SCENARIOS for _, _, test in CORPORA]
    xs = [i + i // 3 for i in range(len(pairs))]  # a gap between training groups
    width = 0.38
    name = METRIC_LABELS.get(metric, metric)
    better = "lower is better" if metric in LOWER_IS_BETTER else "higher is better"
    fig, axes = plt.subplots(len(MODELS), 1, figsize=(11, 4.5 * len(MODELS)), sharex=True, squeeze=False)
    for ax, model in zip(axes[:, 0], MODELS):
        ax.axhline(0, color="#555555", linewidth=1)
        for k, arm in enumerate(ARMS):
            for x, (train, test) in zip(xs, pairs):
                row = df[(df["model"] == model) & (df["arm"] == arm) & (df["scenario"] == train)
                         & (df["test_set"] == test)]
                if row.empty:
                    continue
                row = row.iloc[0]
                pos = x + (k - 0.5) * width
                ax.bar(pos, row["delta_mean"], width, color=ARM_COLORS[arm], edgecolor="white",
                       hatch="//" if row["same_corpus"] else None)
                ax.errorbar(pos, row["delta_mean"], yerr=row["delta_std"], color="#333333", capsize=3,
                            linewidth=1, linestyle="none")
        ax.set_title(f"{MODEL_LABELS[model]}: change in {name} vs baseline ({better})")
        ax.set_ylabel(f"Δ {metric.upper() if metric == 'fpr' else name} vs baseline")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax = axes[-1, 0]
    ax.set_xticks(xs, labels=[CORPUS_LABELS[test] for _, test in pairs], fontsize=9)
    for g, train in enumerate(SINGLE_CORPUS_SCENARIOS):
        ax.text(xs[3 * g + 1], -0.12, f"Trained on {scenario_label(train)}", ha="center", va="top",
                transform=ax.get_xaxis_transform(), fontweight="bold")
    ax.set_xlabel("Tested on (hatched = same corpus, 20% split; error bars = std over seeds)", labelpad=28)
    fig.legend(handles=[Patch(facecolor=ARM_COLORS[a], label=ARM_LABELS[a]) for a in ARMS]
                      + [Patch(facecolor="white", edgecolor="#333333", hatch="//", label="Same-corpus test")],
                      loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def stats_summary(stats: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds of each ablation_stats column, one row per scenario in training-scenario order."""
    summary = stats.groupby("scenario")[STATS_COLUMNS].mean()
    return summary.loc[[s for s in TRAINING_CORPORA if s in summary.index]].reset_index()


def plot_removal_volume(stats: pd.DataFrame):
    """Grouped bars per scenario: mean share of training word occurrences removed by the artifact drop vs
    the random control, annotated with the vocabulary sizes removed and any shortfall (mean over seeds)."""
    summary = stats_summary(stats)
    x = np.arange(len(summary))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - width / 2, summary["artifact_occurrence_share"], width, color=SINGLE_COLOR, edgecolor="white")
    ax.bar(x + width / 2, summary["control_occurrence_share"], width, color=POOLED_COLOR, edgecolor="white")
    top = max(summary[["artifact_occurrence_share", "control_occurrence_share"]].to_numpy().max(), 1e-9)
    for i, row in enumerate(summary.itertuples()):
        note = f"vocab {row.n_removed_vocab:g} vs {row.n_control_vocab:g}"
        if row.shortfall:
            note += f"\nshortfall {row.shortfall:g}"
        ax.text(i, max(row.artifact_occurrence_share, row.control_occurrence_share) + top * 0.02, note,
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels=[scenario_label(s) for s in summary["scenario"]], rotation=20, ha="right")
    ax.set_ylim(0, top * 1.3)
    ax.set_ylabel("Share of training word occurrences removed")
    ax.set_title("Removal volume: artifact words vs frequency-matched random control (mean over seeds)")
    ax.legend(handles=[Patch(facecolor=SINGLE_COLOR, label="Artifact words"),
                       Patch(facecolor=POOLED_COLOR, label="Random control words")], frameon=False, loc="upper left")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def artifact_share(stats: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Per single-corpus training scenario, how much of the training set is artifacts (mean/std over seeds, ddof=1).

    vocab_share = n_removed_vocab / vocabulary_size and occurrence_share = artifact_occurrence_share.
    The baseline vocabulary_size is the word_scores detector's in raw: word_scores is fit with Preprocessor([])
    and min_count 0 (run_experiments.ablation_filters), so its vocabulary is every distinct training token. It is
    constant across test sets for a seed (asserted). Scenarios missing from stats or raw are skipped.
    """
    sizes = raw[raw["detector_name"] == "word_scores"].groupby(["scenario", "seed"])["vocabulary_size"]
    if (sizes.nunique() != 1).any():
        raise ValueError("word_scores vocabulary_size differs across test sets for a seed")
    sizes = sizes.first().rename("vocabulary_size").reset_index()
    df = stats.merge(sizes, on=["scenario", "seed"])
    df = df[df["scenario"].isin(SINGLE_CORPUS_SCENARIOS)].copy()
    df["vocab_share"] = df["n_removed_vocab"] / df["vocabulary_size"]
    df["occurrence_share"] = df["artifact_occurrence_share"]
    columns = ["vocab_share", "occurrence_share", "n_removed_vocab", "vocabulary_size"]
    agg = df.groupby("scenario")[columns].agg(["mean", "std"])
    out = pd.DataFrame({"n_seeds": df.groupby("scenario").size()})
    for column in columns:
        out[f"{column}_mean"] = agg[(column, "mean")]
        if column.endswith("_share"):
            out[f"{column}_std"] = agg[(column, "std")]
    out = out.loc[[s for s in SINGLE_CORPUS_SCENARIOS if s in out.index]].reset_index()
    return out[["scenario", "n_seeds", "vocab_share_mean", "vocab_share_std", "occurrence_share_mean",
                "occurrence_share_std", "n_removed_vocab_mean", "vocabulary_size_mean"]]


def plot_artifact_share(share: pd.DataFrame):
    """Two panels on a shared y-scale: % of the learned vocabulary and % of training token occurrences that are
    artifacts, one bar per single-corpus training set (error bar = std over seeds)."""
    panels = [("vocab_share", "% of learned vocabulary"), ("occurrence_share", "% of training token occurrences")]
    top = max(share[[f"{k}_mean" for k, _ in panels]].to_numpy().max(), 1e-9)
    x = np.arange(len(share))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        mean, std = share[f"{key}_mean"], share[f"{key}_std"].fillna(0)
        ax.bar(x, mean, 0.5, color=SINGLE_COLOR, edgecolor="white")
        ax.errorbar(x, mean, yerr=std, color="#333333", capsize=3, linewidth=1, linestyle="none")
        for xi, m, sd in zip(x, mean, std):
            ax.text(xi, m + sd + top * 0.02, f"{m:.1%}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x, labels=[scenario_label(s) for s in share["scenario"]])
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Training corpus")
        ax.set_ylim(0, top * 1.3)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("Artifacts in each training set (mean over seeds, error bars = std)")
    fig.tight_layout()
    return fig


def load_ablation(results_dir: Path):
    """Return (raw, summary, stats) DataFrames, or raise FileNotFoundError naming the missing files.

    The all-three-corpora summary is optional (the ablation runs single-corpus training only by default);
    when present it adds a row to the heatmaps.
    """
    scenarios = SINGLE_CORPUS_SCENARIOS
    if (results_dir / "summary" / f"summary_{ALL_CORPORA_SCENARIO}.csv").exists():
        scenarios = scenarios + [ALL_CORPORA_SCENARIO]
    needed = ([results_dir / "raw" / "ablation_stats.csv"]
              + [results_dir / "raw" / f"results_{s}.csv" for s in SINGLE_CORPUS_SCENARIOS]
              + [results_dir / "summary" / f"summary_{s}.csv" for s in scenarios])
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise FileNotFoundError("Ablation results missing (run `uv run python -m spam_classifier.run_experiments "
                                "--artifact-ablation` first): " + ", ".join(missing))
    raw = pd.concat([load_raw(s, results_dir).assign(scenario=s) for s in SINGLE_CORPUS_SCENARIOS])
    summary = pd.concat([load_summary(s, results_dir).assign(scenario=s) for s in scenarios])
    return raw, summary, pd.read_csv(results_dir / "raw" / "ablation_stats.csv")


def _save(fig, path: Path):
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main(results_dir: Path = ABLATION_DIR):
    raw, summary, stats = load_ablation(results_dir)
    figures_dir, summary_dir = results_dir / "figures", results_dir / "summary"
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    deltas = paired_deltas(raw)
    readout_path = summary_dir / "ablation_readout.csv"
    deltas.to_csv(readout_path, index=False)
    print(f"Saved {readout_path}")
    for metric in METRICS:
        _save(plot_delta_readout(deltas, metric), figures_dir / f"ablation_delta_{metric}.png")
    for detector in HEATMAP_DETECTORS:
        for metric in ["fpr", "f1"]:
            _save(plot_cross_corpus_heatmap(summary, detector, metric), figures_dir / f"{metric}_heatmap_{detector}.png")
    _save(plot_removal_volume(stats), figures_dir / "ablation_removal_volume.png")
    stats_path = summary_dir / "ablation_stats_summary.csv"
    stats_summary(stats).to_csv(stats_path, index=False)
    print(f"Saved {stats_path}")
    share = artifact_share(stats, raw)
    _save(plot_artifact_share(share), figures_dir / "artifact_share.png")
    share_path = summary_dir / "artifact_share.csv"
    share.to_csv(share_path, index=False)
    print(f"Saved {share_path}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:
        raise SystemExit(str(error))
