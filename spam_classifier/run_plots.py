"""Plot the single-corpus results, the pooled results on unseen and seen corpora, Naive Bayes vs
the word-score filter, and pool the unseen-corpus results.

Run with: uv run python -m spam_classifier.run_plots
(after run_experiments has written the raw and summary CSVs)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .evaluation.report import ALL_CORPORA_SCENARIO, TRAINING_CORPORA
from .evaluation import (plot_cross_corpus_heatmap, plot_pooled_vs_single, plot_seen_corpus_dots,
                         plot_model_difference_heatmap, plot_model_scatter)

RESULTS_DIR = Path("docs/experiment_results")
SINGLE_CORPUS_SCENARIOS = ["enron", "spamassassin", "ling"]
DETECTORS = ["naive_bayes_keep_all", "word_scores"]
# pooled scenario -> test set of the corpus left out of training
POOLED_UNSEEN = {
    "enron_spamassassin": "ling_spam_test",
    "enron_ling": "spamassassin_test",
    "spamassassin_ling": "enron_test",
}
UNSEEN_METRICS = ["fpr", "f1", "recall"]


def load_summary(scenario: str, results_dir: Path) -> pd.DataFrame:
    return pd.read_csv(results_dir / "summary" / f"summary_{scenario}.csv")


def load_raw(scenario: str, results_dir: Path) -> pd.DataFrame:
    return pd.read_csv(results_dir / "raw" / f"results_{scenario}.csv")


def pooled_unseen_table(results_dir: Path) -> pd.DataFrame:
    """One row per (pooled scenario, detector), on the test set of the corpus left out of training."""
    rows = []
    for scenario, test_set in POOLED_UNSEEN.items():
        df = load_summary(scenario, results_dir)
        for detector in DETECTORS:
            row = df[(df["detector_name"] == detector) & (df["test_set"] == test_set)].iloc[0]
            rows.append({"scenario": scenario, "detector_name": detector, "test_set": test_set,
                         **{f"{m}_{stat}": row[f"{m}_{stat}"] for m in UNSEEN_METRICS for stat in ("mean", "std")}})
    return pd.DataFrame(rows)


def main(results_dir: Path = RESULTS_DIR):
    summary = pd.concat([load_summary(s, results_dir).assign(scenario=s)
                         for s in SINGLE_CORPUS_SCENARIOS + [ALL_CORPORA_SCENARIO]])
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for detector in DETECTORS:
        for metric in ["fpr", "f1"]:
            fig = plot_cross_corpus_heatmap(summary, detector, metric)
            path = figures_dir / f"{metric}_heatmap_{detector}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"Saved {path}")
    all_summary = pd.concat([load_summary(s, results_dir).assign(scenario=s)
                             for s in SINGLE_CORPUS_SCENARIOS + list(POOLED_UNSEEN)])
    for detector in DETECTORS:
        for metric in ["fpr", "f1"]:
            fig = plot_pooled_vs_single(all_summary, detector, metric)
            path = figures_dir / f"pooled_{metric}_{detector}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"Saved {path}")
    seen_summary = pd.concat([all_summary, load_summary(ALL_CORPORA_SCENARIO, results_dir).assign(scenario=ALL_CORPORA_SCENARIO)])
    for detector in DETECTORS:
        for metric in ["f1", "fpr"]:
            fig = plot_seen_corpus_dots(seen_summary, detector, metric)
            path = figures_dir / f"seen_{metric}_{detector}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"Saved {path}")
    raw = pd.concat([load_raw(s, results_dir).assign(scenario=s) for s in TRAINING_CORPORA])
    for metric in ["f1", "fpr"]:
        fig = plot_model_difference_heatmap(raw, metric)
        path = figures_dir / f"model_diff_{metric}_heatmap.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")
    fig = plot_model_scatter(pd.concat([load_summary(s, results_dir).assign(scenario=s) for s in TRAINING_CORPORA]))
    path = figures_dir / "model_scatter.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")
    pooled_path = results_dir / "summary" / "pooled_unseen.csv"
    pooled_unseen_table(results_dir).to_csv(pooled_path, index=False)
    print(f"Saved {pooled_path}")


if __name__ == "__main__":
    main()
