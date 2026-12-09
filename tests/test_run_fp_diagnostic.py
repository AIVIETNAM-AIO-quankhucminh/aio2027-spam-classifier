import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from spam_classifier.dataset import Email
from spam_classifier.evaluation import Evaluator
from spam_classifier import run_fp_diagnostic as fp


def train_emails():
    return [
        Email(message="buy cheap pills now", is_spam=True),
        Email(message="buy now cheap offer", is_spam=True),
        Email(message="meeting agenda for monday now", is_spam=False),
        Email(message="project agenda review monday", is_spam=False),
    ]


def fitted(kind):
    f = fp.new_filter(kind)
    f.fit(train_emails())
    return f


FP_EMAIL = Email(message="Buy the agenda agenda monday")  # ham-labelled but spammy


class ContributionTest(unittest.TestCase):
    def test_nb_terms_plus_prior_equal_log_odds(self):
        f = fitted("nb")
        terms = fp.token_contributions_nb(f, FP_EMAIL)
        prior = math.log(f.prob_spam / f.prob_normal)
        self.assertAlmostEqual(sum(v for _, v in terms) + prior, f.log_odds(FP_EMAIL))

    def test_nb_term_hand_computed_and_unseen_skipped(self):
        f = fitted("nb")
        terms = fp.token_contributions_nb(f, Email(message="buy zzz"))
        self.assertEqual([t for t, _ in terms], ["buy"])
        expected = math.log(((2 + 1) / (f.total_spam_words + f.vocab_size)) / ((0 + 1) / (f.total_normal_words + f.vocab_size)))
        self.assertAlmostEqual(terms[0][1], expected)

    def test_nb_counts_each_occurrence(self):
        terms = fp.token_contributions_nb(fitted("nb"), FP_EMAIL)
        self.assertEqual([t for t, _ in terms].count("agenda"), 2)

    def test_ws_contributions_sum_to_score_minus_threshold(self):
        f = fitted("ws")
        terms = fp.token_contributions_ws(f, FP_EMAIL)
        self.assertAlmostEqual(sum(v for _, v in terms), f.score(FP_EMAIL) - 0.5)
        self.assertEqual(sorted(t for t, _ in terms), ["agenda", "buy", "monday"])  # set, not per occurrence

    def test_ws_hand_computed(self):
        f = fitted("ws")
        terms = dict(fp.token_contributions_ws(f, Email(message="cheap agenda")))
        self.assertAlmostEqual(terms["cheap"], (1.0 - 0.5) / 2)
        self.assertAlmostEqual(terms["agenda"], (0.0 - 0.5) / 2)

    def test_ws_no_known_words(self):
        self.assertEqual(fp.token_contributions_ws(fitted("ws"), Email(message="zzz qqq")), [])


class AggregationTest(unittest.TestCase):
    def setUp(self):
        self.emails = [Email(message="Cheap pills\nnow"), Email(message="cheap offer now now")]

    def test_ranking_totals_and_top_k(self):
        f = fitted("nb")
        rows = fp.aggregate_fp_contributions(f, self.emails, "nb")
        totals = [r["total_contribution"] for r in rows]
        self.assertEqual(totals, sorted(totals, reverse=True))
        by_token = {r["token"]: r for r in rows}
        cheap = fp.token_contributions_nb(f, Email(message="cheap"))[0][1]
        self.assertAlmostEqual(by_token["cheap"]["total_contribution"], 2 * cheap)
        self.assertAlmostEqual(by_token["cheap"]["mean_contribution"], cheap)
        self.assertEqual(by_token["cheap"]["n_fp_emails_containing"], 2)
        self.assertEqual(by_token["now"]["n_fp_emails_containing"], 2)  # emails, not occurrences
        self.assertEqual((by_token["cheap"]["train_spam_count"], by_token["cheap"]["train_ham_count"]), (2, 0))
        self.assertEqual(len(fp.aggregate_fp_contributions(f, self.emails, "nb", top_k=2)), 2)

    def test_ws_kind(self):
        rows = fp.aggregate_fp_contributions(fitted("ws"), self.emails, "ws")
        self.assertEqual(rows[0]["label"], "")
        self.assertIn("cheap", {r["token"] for r in rows})

    def test_context_from_different_emails_newlines_collapsed(self):
        rows = fp.aggregate_fp_contributions(fitted("nb"), self.emails, "nb")
        context = {r["token"]: r["context"] for r in rows}["cheap"].split(fp.SNIPPET_SEPARATOR)
        self.assertEqual(context, ["Cheap pills now", "cheap offer now now"])


class FalsePositiveTest(unittest.TestCase):
    def test_count_matches_evaluator(self):
        test = [Email(message="buy cheap now", is_spam=False), Email(message="agenda monday", is_spam=False),
                Email(message="cheap pills", is_spam=True), Email(message="buy offer", is_spam=False)]
        for kind in ("nb", "ws"):
            f = fitted(kind)
            self.assertEqual(len(fp.false_positives(f, test)), Evaluator(test).evaluate(f)["fp"])
            self.assertGreater(len(fp.false_positives(f, test)), 0)


class RawTextTest(unittest.TestCase):
    TEXT = "Visit http://Cheap.example.com/deal or mail cheap@pills.com. A cheap offer."

    def test_span_fraction(self):
        self.assertEqual(fp.span_stats("cheap", self.TEXT), (3, 2))  # URL host, email local part; plain word is outside
        self.assertEqual(fp.span_stats("offer", self.TEXT), (1, 0))
        self.assertEqual(fp.span_stats("missing", self.TEXT), (0, 0))

    def test_bare_domain_and_www(self):
        self.assertEqual(fp.span_stats("example", "see www.example.org now"), (1, 1))
        self.assertEqual(fp.span_stats("example", "see example.org/x now"), (1, 1))

    def test_num_token(self):
        self.assertEqual(fp.span_stats("<num>", "call 555 or www.a.com/12"), (2, 1))

    def test_snippet(self):
        text = "x" * 100 + " Cheap\n\nthing " + "y" * 100
        self.assertEqual(fp.snippet("cheap", text), "x" * 39 + " Cheap thing " + "y" * 32)
        self.assertIsNone(fp.snippet("absent", text))


class OutputTest(unittest.TestCase):
    def test_to_label_dedup_and_order(self):
        def row(token, total, context):
            return {"token": token, "total_contribution": total, "context": context, "n_occurrences": 2, "n_in_span": 1}
        merged = fp.build_to_label({"a_to_b_ws": [row("x", 1.0, "ctx1"), row("y", 5.0, "")],
                                    "a_to_b_nb": [row("x", 3.0, "ctx2")]})
        self.assertEqual([r["token"] for r in merged], ["x", "y"])
        self.assertEqual(merged[0]["appears_in"], "a_to_b_ws;a_to_b_nb")
        self.assertEqual(merged[0]["max_total_contribution"], 3.0)
        self.assertEqual(merged[0]["context"], "ctx1 || ctx2")
        self.assertEqual(merged[0]["frac_in_url_or_email"], 0.5)

    def test_run_diagnostic_writes_files(self):
        corpora = {
            "a": train_emails() * 3,
            "b": [Email(message="buy cheap now", is_spam=False), Email(message="agenda monday", is_spam=False),
                  Email(message="cheap pills", is_spam=True)] * 2,
            "c": [Email(message="cheap offer http://x.com/cheap", is_spam=False), Email(message="meeting now", is_spam=True)] * 2,
        }
        with tempfile.TemporaryDirectory() as d:
            fp.run_diagnostic(corpora, Path(d))
            files = {p.name for p in Path(d).iterdir()}
            self.assertEqual(len([n for n in files if n.startswith("fp_tokens_")]), 12)
            self.assertEqual(len(pd.read_csv(Path(d) / "fp_summary.csv")), 12)
            self.assertIn("to_label.csv", files)


if __name__ == "__main__":
    unittest.main()
