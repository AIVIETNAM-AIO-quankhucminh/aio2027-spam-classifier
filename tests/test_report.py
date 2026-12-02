import unittest
from spam_classifier.evaluation.report import top_words,dataset_stats,results_table,plot_confusion_matrix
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