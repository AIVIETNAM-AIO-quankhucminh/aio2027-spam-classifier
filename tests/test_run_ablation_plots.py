import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from spam_classifier.run_ablation_plots import (MODELS, ARMS, artifact_share, load_ablation, main, paired_deltas, plot_artifact_share, plot_delta_readout,
                                                plot_removal_volume)
from spam_classifier.run_experiments import TEST_SET_NAMES
from spam_classifier.evaluation.report import plot_cross_corpus_heatmap

DETECTORS = ["always_not_spam", "word_scores", "naive_bayes_keep_all", "word_scores_no_artifacts",
             "naive_bayes_no_artifacts", "word_scores_random_control", "naive_bayes_random_control"]
SINGLE = ["enron", "spamassassin", "ling"]
ALL = "enron_spamassassin_ling"


def raw_rows(scenario, seeds=(1, 2)):
    """Every detector on every test set; each metric = detector index / 10 + seed / 100 + test index / 1000."""
    rows = []
    for seed in seeds:
        for d, detector in enumerate(DETECTORS):
            for t, test in enumerate(TEST_SET_NAMES.values()):
                value = d / 10 + seed / 100 + t / 1000
                rows.append({"seed": seed, "detector_name": detector, "test_set": test,
                             "fpr": value, "f1": value, "recall": value, "vocabulary_size": 1000 * seed})
    return pd.DataFrame(rows).assign(scenario=scenario)


def write_results(directory: Path, include_all: bool = True):
    (directory / "raw").mkdir()
    (directory / "summary").mkdir()
    stats = []
    for scenario in SINGLE + ([ALL] if include_all else []):
        raw = raw_rows(scenario).drop(columns="scenario")
        if scenario in SINGLE:
            raw.to_csv(directory / "raw" / f"results_{scenario}.csv", index=False)
        summary = raw.groupby(["detector_name", "test_set"])[["fpr", "f1"]].agg(["mean", "std"])
        summary.columns = [f"{m}_{s}" for m, s in summary.columns]
        summary.reset_index().to_csv(directory / "summary" / f"summary_{scenario}.csv", index=False)
        for seed in (1, 2):
            stats.append({"seed": seed, "scenario": scenario, "n_removed_vocab": 50, "n_control_vocab": 48,
                          "shortfall": 2, "artifact_occurrence_share": 0.03, "control_occurrence_share": 0.029})
    pd.DataFrame(stats).to_csv(directory / "raw" / "ablation_stats.csv", index=False)


class PairedDeltasTest(unittest.TestCase):
    def setUp(self):
        base = {"scenario": "enron", "test_set": "enron_test"}
        values = {  # seed -> (baseline, no_artifacts, random_control) of word_scores fpr
            1: (0.10, 0.07, 0.09),
            2: (0.20, 0.13, 0.19),
        }
        rows = []
        for seed, (baseline, artifact, control) in values.items():
            for detector, value in [("word_scores", baseline), ("word_scores_no_artifacts", artifact),
                                    ("word_scores_random_control", control)]:
                rows.append({**base, "seed": seed, "detector_name": detector, "fpr": value})
        # a cross-corpus test set, and the naive_bayes model, with constant values
        for seed in values:
            for detector in ["naive_bayes_keep_all", "naive_bayes_no_artifacts", "naive_bayes_random_control"]:
                rows.append({**base, "seed": seed, "detector_name": detector, "fpr": 0.5})
            for detector in ["word_scores", "word_scores_no_artifacts", "word_scores_random_control"]:
                rows.append({**base, "test_set": "ling_spam_test", "seed": seed, "detector_name": detector, "fpr": 0.3})
        for r in rows:
            r.update(f1=r["fpr"], recall=r["fpr"])
        self.deltas = paired_deltas(pd.DataFrame(rows))

    def row(self, arm, test_set="enron_test", model="word_scores", metric="fpr"):
        d = self.deltas
        return d[(d["arm"] == arm) & (d["test_set"] == test_set) & (d["model"] == model) & (d["metric"] == metric)].iloc[0]

    def test_delta_mean_and_std_over_seeds(self):
        row = self.row("no_artifacts")  # deltas -0.03 and -0.07
        self.assertAlmostEqual(row["baseline_mean"], 0.15)
        self.assertAlmostEqual(row["arm_mean"], 0.10)
        self.assertAlmostEqual(row["delta_mean"], -0.05)
        self.assertAlmostEqual(row["delta_std"], 0.028284271, places=6)  # ddof=1
        self.assertAlmostEqual(self.row("random_control")["delta_mean"], -0.01)

    def test_artifact_minus_control(self):
        row = self.row("no_artifacts")  # per seed -0.02 and -0.06
        self.assertAlmostEqual(row["artifact_minus_control_mean"], -0.04)
        self.assertAlmostEqual(row["artifact_minus_control_std"], 0.028284271, places=6)

    def test_same_vs_cross_corpus_flag(self):
        self.assertTrue(self.row("no_artifacts")["same_corpus"])
        self.assertFalse(self.row("no_artifacts", test_set="ling_spam_test")["same_corpus"])

    def test_models_and_columns(self):
        self.assertEqual(set(self.deltas["model"]), {"word_scores", "naive_bayes"})
        self.assertEqual(self.row("no_artifacts", model="naive_bayes")["delta_mean"], 0)
        self.assertIn("artifact_minus_control_std", self.deltas.columns)


class ArtifactShareTest(unittest.TestCase):
    def test_table_math(self):
        stats = pd.DataFrame([{"seed": 1, "scenario": "enron", "n_removed_vocab": 100, "artifact_occurrence_share": 0.02},
                              {"seed": 2, "scenario": "enron", "n_removed_vocab": 300, "artifact_occurrence_share": 0.04}])
        raw = pd.concat([raw_rows("enron"), raw_rows("ling")])  # vocabulary_size 1000 * seed; ling not in stats
        row = artifact_share(stats, raw).iloc[0]  # vocab shares 0.10 and 0.15
        self.assertEqual(row["scenario"], "enron")
        self.assertAlmostEqual(row["vocab_share_mean"], 0.125)
        self.assertAlmostEqual(row["vocab_share_std"], 0.035355339, places=6)
        self.assertAlmostEqual(row["occurrence_share_mean"], 0.03)
        self.assertAlmostEqual(row["occurrence_share_std"], 0.014142136, places=6)
        self.assertEqual(row["n_removed_vocab_mean"], 200)
        self.assertEqual(row["vocabulary_size_mean"], 1500)
        self.assertEqual(len(artifact_share(stats, raw)), 1)

    def test_vocabulary_size_must_be_constant_across_test_sets(self):
        stats = pd.DataFrame([{"seed": 1, "scenario": "enron", "n_removed_vocab": 1, "artifact_occurrence_share": 0.1}])
        raw = raw_rows("enron", seeds=(1,))
        raw.loc[(raw["detector_name"] == "word_scores").idxmax(), "vocabulary_size"] = 5
        with self.assertRaises(ValueError):
            artifact_share(stats, raw)

    def test_figure_returns_figure(self):
        stats = pd.DataFrame([{"seed": s, "scenario": sc, "n_removed_vocab": 10 * s, "artifact_occurrence_share": 0.02}
                              for s in (1, 2) for sc in SINGLE])
        fig = plot_artifact_share(artifact_share(stats, pd.concat([raw_rows(sc) for sc in SINGLE])))
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)


class FiguresAndMainTest(unittest.TestCase):
    def test_figure_functions_return_figures(self):
        deltas = paired_deltas(pd.concat([raw_rows(s) for s in SINGLE]))
        for metric in ["fpr", "f1", "recall"]:
            fig = plot_delta_readout(deltas, metric)
            self.assertIsInstance(fig, plt.Figure)
            plt.close(fig)
        with tempfile.TemporaryDirectory() as tmp:
            write_results(Path(tmp))
            _, _, stats = load_ablation(Path(tmp))
        fig = plot_removal_volume(stats)
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_main_writes_expected_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_results(directory)
            main(directory)
            figures = {p.name for p in (directory / "figures").iterdir()}
            expected = {f"ablation_delta_{m}.png" for m in ["fpr", "f1", "recall"]} | {"ablation_removal_volume.png", "artifact_share.png"}
            for detector in ["word_scores", "naive_bayes_keep_all"] + [f"{m}_{a}" for m in MODELS for a in ARMS]:
                expected |= {f"fpr_heatmap_{detector}.png", f"f1_heatmap_{detector}.png"}
            self.assertEqual(figures, expected)
            readout = pd.read_csv(directory / "summary" / "ablation_readout.csv")
            self.assertEqual(len(readout), 3 * 2 * 3 * 2 * 3)  # scenarios x models x arms x metrics x test sets
            self.assertTrue((directory / "summary" / "ablation_stats_summary.csv").exists())
            self.assertEqual(len(pd.read_csv(directory / "summary" / "artifact_share.csv")), 3)

    def test_main_without_all_three_scenario(self):
        """The ablation runs single-corpus training only: no all-three summary, heatmaps get 3 rows."""
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_results(directory, include_all=False)
            main(directory)
            self.assertTrue((directory / "figures" / "fpr_heatmap_naive_bayes_no_artifacts.png").exists())
            _, summary, _ = load_ablation(directory)
            fig = plot_cross_corpus_heatmap(summary, "naive_bayes_no_artifacts", "fpr")
            self.assertEqual(len(fig.axes[0].get_yticks()), 3)
            plt.close(fig)

    def test_missing_dir_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "run_experiments"):
                main(Path(tmp) / "nope")


if __name__ == "__main__":
    unittest.main()
