import unittest
from spam_classifier.evaluation.report import top_words,dataset_stats,results_table,plot_confusion_matrix, summarize_seeds, plot_cross_corpus_heatmap, plot_pooled_vs_single, plot_seen_corpus_dots, TRAINING_CORPORA, COMPARE_METRICS
from spam_classifier.dataset.email_message import Email
import matplotlib
class ReportTest(unittest.TestCase):
    def test_top_words(self):
        counts = {"a": 1, "b": 5, "c": 3}
        self.assertEqual(top_words(counts,k=2),[('b',5),('c',3)])
        self.assertEqual(top_words(counts,k=10),[('b',5),('c',3),('a',1)])

    def test_dataset_stats(self):
        emails = [
                Email(message ="win money", is_spam=True),
                Email(message='dear friend', is_spam=False),
                Email(message="  ", is_spam = False)
        ]
        
        stats = dataset_stats(emails)
        self.assertEqual(stats['num_emails'],3)
        self.assertEqual(stats['num_spam'],1)
        self.assertEqual(stats['num_not_spam'],2)
        self.assertEqual(stats['num_empty_messages'],1)

        blank_stats= dataset_stats([])  
        self.assertEqual(blank_stats['num_emails'],0)
        self.assertEqual(blank_stats['num_spam'],0)
        self.assertEqual(blank_stats['num_not_spam'],0)
        self.assertEqual(blank_stats['num_empty_messages'],0)

    def test_results_table(self):
        # always_not_spam never predicts spam, so tp = fp = 0 on every test set.
        # enron: 965 emails = 150 spam + 815 not spam
        metrics={"accuracy": 0.8446,   # (tp + tn) / total = 815 / 965
            "precision": 0.0,           # tp + fp = 0 -> 0.0
            "recall": 0.0,              # tp / (tp + fn) = 0 / 150
            "f1": 0.0,
            "tp": 0,
            "tn": 815,
            "fp": 0,
            "fpr": 0.0,                 # fp / (fp + tn) = 0 / 815
            "fn": 150,
            "fnr": 1.0,                 # fn / (fn + tp) = 150 / 150
            "vocabulary_size": 0,       # not a WordScoreFilter -> empty vocab
            "top_spam_words": [],
            "avg_tokens": 0.0}          # no preprocessor -> 0.0


        results = {'always_not_spam':{'enron':metrics}}
        rows = results_table(results)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['detector_name'],'always_not_spam')
        self.assertEqual(rows[0]['test_set'],'enron')
        self.assertEqual(rows[0]["accuracy"],0.8446)
        self.assertEqual(rows[0]['precision'],0.0)
        self.assertEqual(rows[0]['recall'],0.0)
        self.assertEqual(rows[0]['f1'],0.0)
        self.assertEqual(rows[0]['tp'],0)
        self.assertEqual(rows[0]['tn'],815)
        self.assertEqual(rows[0]['fp'],0)
        self.assertEqual(rows[0]['fn'],150)
        self.assertEqual(rows[0]['fpr'],0.0)
        self.assertEqual(rows[0]['fnr'],1.0)
        self.assertEqual(rows[0]['vocabulary_size'],0)
        self.assertEqual(rows[0]['avg_tokens'],0.0)
        self.assertNotIn('top_spam_words',rows[0])

    def test_summarize_seeds(self):
        def row(seed, fpr):
            return {"seed": seed, "detector_name": "d", "test_set": "enron_test", **{m: 0.0 for m in COMPARE_METRICS}, "fpr": fpr}
        rows = [row(1, 0.1), row(2, 0.2), row(3, 0.3), row(1, 0.5) | {"test_set": "ling_spam_test"}]
        summary = summarize_seeds(rows)
        self.assertEqual(len(summary), 2)
        self.assertEqual(summary[0]["test_set"], "enron_test")
        self.assertAlmostEqual(summary[0]["fpr_mean"], 0.2)
        self.assertAlmostEqual(summary[0]["fpr_std"], 0.1)  # sample std, ddof=1
        self.assertEqual(summary[0]["f1_mean"], 0.0)
        self.assertAlmostEqual(summary[1]["fpr_mean"], 0.5)

    def test_plot_cross_corpus_heatmap(self):
        tests = ["enron_test", "spamassassin_test", "ling_spam_test"]
        rows = [{"scenario": s, "detector_name": "d", "test_set": t, "fpr_mean": 0.1 * i, "fpr_std": 0.01}
                for i, s in enumerate(["enron", "spamassassin", "ling", "enron_spamassassin_ling"]) for t in tests]
        fig = plot_cross_corpus_heatmap(rows, "d", "fpr")
        self.assertIsInstance(fig, matplotlib.figure.Figure)
        ax = fig.axes[0]
        self.assertEqual(ax.images[0].get_array().shape, (4, 3))
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()][-1], "All three")
        self.assertIn("0.300 ± 0.010", [t.get_text() for t in ax.texts])
        self.assertIn("0.100 ± 0.010", [t.get_text() for t in ax.texts])
        self.assertEqual(ax.get_xlabel(), "Tested on")
        self.assertEqual(ax.get_ylabel(), "Trained on")

    def test_plot_pooled_vs_single(self):
        scenarios = {"enron": 0.1, "spamassassin": 0.2, "ling": 0.3,
                     "enron_spamassassin": 0.4, "enron_ling": 0.5, "spamassassin_ling": 0.6}
        tests = ["enron_test", "spamassassin_test", "ling_spam_test"]
        rows = [{"scenario": s, "detector_name": "d", "test_set": t, "fpr_mean": v, "fpr_std": 0.01}
                for s, v in scenarios.items() for t in tests]
        fig = plot_pooled_vs_single(rows, "d", "fpr")
        self.assertIsInstance(fig, matplotlib.figure.Figure)
        ax = fig.axes[0]
        # 3 held-out corpora x (2 single + 1 combined) bars
        self.assertEqual(len(ax.patches), 9)
        heights = sorted(round(p.get_height(), 2) for p in ax.patches)
        self.assertEqual(heights, [0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.4, 0.5, 0.6])
        # only the combined bars carry a value label
        self.assertEqual({"0.400", "0.500", "0.600"} & {t.get_text() for t in ax.texts}, {"0.400", "0.500", "0.600"})

    def test_plot_seen_corpus_dots(self):
        tests = {"enron": "enron_test", "spamassassin": "spamassassin_test", "ling": "ling_spam_test"}
        values = {s: 0.9 + 0.01 * len(c) for s, c in TRAINING_CORPORA.items()}
        rows = [{"scenario": s, "detector_name": "d", "test_set": tests[k], "f1_mean": values[s], "f1_std": 0.002}
                for s, corpora in TRAINING_CORPORA.items() for k in corpora]
        fig = plot_seen_corpus_dots(rows, "d", "f1")
        self.assertIsInstance(fig, matplotlib.figure.Figure)
        ax = fig.axes[0]
        # 3 test corpora x (alone + 2 two-corpus pools + all three) dots
        xs = sorted(round(c.lines[0].get_xdata()[0], 2) for c in ax.containers)
        self.assertEqual(xs, [0.91] * 3 + [0.92] * 6 + [0.93] * 3)
        # only the all-three dots carry a value label
        self.assertEqual([t.get_text() for t in ax.texts if t.get_text()[0].isdigit()], ["0.930"] * 3)
        # zoomed to the data, not from 0
        self.assertGreater(ax.get_xlim()[0], 0.8)

    def test_plot_confusion_matrix(self):
        fig = plot_confusion_matrix(metrics={"tp": 0, "tn": 815, "fp": 0, "fn": 150})
        
        #ensure output is fig to visualize by streamlit
        self.assertIsInstance(fig,matplotlib.figure.Figure)

        #ensure tp,tn,fp,fn is plotted correctly
        ax = fig.axes[0]
        texts = [t.get_text() for t in ax.texts]
        self.assertIn('TP: 0',texts)
        self.assertIn('TN: 815',texts)
        self.assertIn('FP: 0',texts)
        self.assertIn('FN: 150',texts)