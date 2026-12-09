import tempfile
import unittest
from pathlib import Path

from spam_classifier.dataset import Email
from spam_classifier.preprocessing import ArtifactPreprocessor, STEPS, clean_with_spans
from spam_classifier.preprocessing.artifact_preprocessor import strip_forwarded_headers
from spam_classifier.run_detector_gate import score_spans, span_report
from spam_classifier.run_span_audit import audit_spans, write_audit, has_labels, share_rows


def words(text):
    return text.split()


class StripForwardedHeadersTest(unittest.TestCase):
    def test_outlook_block(self):
        text = ("Please see below.\n-----Original Message-----\nFrom: John Smith [mailto:js@x.com]\n"
                "Sent: Monday, March 3, 2001 10:30 AM\nTo: Jane Doe\nCc: Bob\nSubject: RE: Budget meeting\n\nSee you at noon.")
        self.assertEqual(words(strip_forwarded_headers(text)), ["Please", "see", "below.", "Budget", "meeting", "See", "you", "at", "noon."])

    def test_lotus_forwarded_block(self):
        text = ("---------------------- Forwarded by Bob Ray/HOU/ECT on 01/02/2000 10:00 AM ---------------------------\n"
                "Jane Doe\n03/01/2000 09:00 AM\nTo: Bob Ray/HOU/ECT@ECT\ncc:\nSubject: Fwd: Plan\nBody text")
        self.assertEqual(words(strip_forwarded_headers(text)), ["Jane", "Doe", "03/01/2000", "09:00", "AM", "Plan", "Body", "text"])

    def test_begin_forwarded_message(self):
        self.assertEqual(words(strip_forwarded_headers("Begin forwarded message:\nhello")), ["hello"])

    def test_quoted_lines(self):
        text = "> From: a b\n> > Sent: Tuesday\n> > > Message-ID: <12@x>\n> real content"
        self.assertEqual(words(strip_forwarded_headers(text)), [">", "real", "content"])

    def test_spaced_ling_forms(self):
        text = "subject : re : meeting notes message - id : <12 @ x> from : jdoe to : me reply - to : x"
        out = words(strip_forwarded_headers(text))
        self.assertEqual(out, ["meeting", "notes"])

    def test_field_value_bounded(self):
        text = "From: " + "x" * 500 + "\nnext"
        out = strip_forwarded_headers(text)
        self.assertIn("next", out)
        self.assertGreater(len(out), 250)  # only 200 chars of the value go

    def test_lotus_addresses(self):
        self.assertEqual(words(strip_forwarded_headers("ask Jane Doe/HOU/ECT@ECT today")), ["ask", "today"])
        self.assertEqual(words(strip_forwarded_headers("ask jane doe / hou / ect @ ect today")), ["ask", "today"])

    def test_subject_keeps_text_and_drops_prefixes(self):
        self.assertEqual(words(strip_forwarded_headers("Subject: Re: FW: fwd: Quarterly plan")), ["Quarterly", "plan"])
        self.assertEqual(words(strip_forwarded_headers("subject : re : fw : quarterly plan")), ["quarterly", "plan"])

    def test_prose_kept(self):
        for prose in ["I sent it to you on the date we agreed.", "the subject of the talk is from the past",
                      "He said to call; we met on Date night to discuss cc lists.", "send to: nobody"]:
            self.assertEqual(strip_forwarded_headers(prose), prose)


class CleanWithSpansTest(unittest.TestCase):
    TEXT = ("<b>Hi</b>&nbsp;<!-- c --><style>p {x}</style> see http://x.com/a abc123 \n"
            "From: a b\n_______________________________________________\nlist mailing list\nbody")

    def test_steps_recorded(self):
        _, spans = clean_with_spans(self.TEXT)
        steps = {s for s, _ in spans}
        self.assertEqual(steps, set(STEPS))
        by_step = lambda step: [r for s, r in spans if s == step]
        self.assertIn("<b>", by_step("html"))
        self.assertIn("</b>", by_step("html"))
        self.assertIn("&nbsp;", by_step("html"))
        self.assertIn("<!-- c -->", by_step("html"))
        self.assertIn("p {x}", by_step("html"))
        self.assertEqual(by_step("url_email"), ["http://x.com/a"])
        self.assertEqual(by_step("artifact_token"), ["abc123"])
        self.assertTrue(any(r.startswith("From:") for r in by_step("header")))
        self.assertTrue(by_step("footer"))

    def test_tokens_identical_with_and_without_spans(self):
        pre = ArtifactPreprocessor([])
        for text in [self.TEXT, "plain words 42 here", "", "<p>only</p> x9z"]:
            self.assertEqual(pre.clean_and_tokenize(text, [])[1], pre.tokenize_text(text))
            cleaned, tokens = pre.clean_and_tokenize(text, [])
            self.assertEqual(cleaned, pre.clean(text))


def make_corpora():
    html_mail = [Email(message=f"<p>hello {i}</p> from the list. abc{i}x") for i in range(40)]
    plain = [Email(message=f"From: a{i}\nbody text {i}") for i in range(40)]
    return {"enron": html_mail, "ling": plain}


class SpanAuditTest(unittest.TestCase):
    def test_cap_and_stratification(self):
        samples, shares = audit_spans(make_corpora())
        per_step = {}
        for row in samples:
            per_step[row["step"]] = per_step.get(row["step"], 0) + 1
        self.assertEqual(per_step["html"], 30)
        self.assertEqual(per_step["header"], 30)
        self.assertEqual(per_step["artifact_token"], 30)
        self.assertNotIn("footer", per_step)  # no footer spans: fewer than the cap, here none
        self.assertEqual(shares["html"]["n_spans"], 80)
        self.assertEqual([r["span_id"] for r in samples], list(range(1, len(samples) + 1)))
        self.assertEqual({r["correct"] for r in samples}, {""})

    def test_fewer_than_cap_and_columns(self):
        samples, shares = audit_spans({"enron": [Email(message="<b>hi</b>")]})
        self.assertEqual([r["removed_text"] for r in samples], ["<b>", "</b>"])
        self.assertEqual(samples[0]["context"], "<b>hi</b>")
        self.assertEqual(shares["html"], {"n_spans": 2, "n_tokens": 0})  # one-letter tokens do not count

    def test_deterministic(self):
        self.assertEqual(audit_spans(make_corpora()), audit_spans(make_corpora()))

    def test_share_rows(self):
        _, shares = audit_spans(make_corpora())
        rows = share_rows(shares)
        self.assertAlmostEqual(sum(r["token_share"] for r in rows), 1.0)

    def test_no_overwrite_when_labeled(self):
        samples, shares = audit_spans(make_corpora())
        with tempfile.TemporaryDirectory() as tmp:
            audit, share = Path(tmp) / "span_audit.csv", Path(tmp) / "shares.csv"
            self.assertTrue(write_audit(samples, shares, audit, share))
            self.assertFalse(has_labels(audit))
            text = audit.read_text()
            audit.write_text(text.replace(",\n", ",y\n", 1))
            self.assertTrue(has_labels(audit))
            labeled = audit.read_text()
            self.assertFalse(write_audit(samples, shares, audit, share))
            self.assertEqual(audit.read_text(), labeled)


class SpanGateTest(unittest.TestCase):
    SHARES = {"html": 0.5, "header": 0.3, "footer": 0.1, "url_email": 0.1}

    def rows(self, step, answers):
        return [{"step": step, "correct": a} for a in answers]

    def test_weighted_precision(self):
        labeled = self.rows("html", ["y", "y", "y", "n"]) + self.rows("header", ["Y", "n"])
        result = score_spans(labeled, self.SHARES)
        self.assertAlmostEqual(result["per_step"]["html"]["precision"], 0.75)
        self.assertAlmostEqual(result["per_step"]["header"]["precision"], 0.5)
        # footer and url_email unlabeled: renormalise over html (0.5) and header (0.3)
        self.assertAlmostEqual(result["precision"], (0.5 * 0.75 + 0.3 * 0.5) / 0.8)
        self.assertEqual(result["unlabeled_steps"], ["footer", "url_email"])
        self.assertFalse(result["passed"])

    def test_pass(self):
        result = score_spans(self.rows("html", ["y"] * 9 + ["n"]) + self.rows("header", ["y"] * 8 + ["n", "n"]), self.SHARES)
        self.assertTrue(result["passed"])
        self.assertIn("PASS", span_report(result)[-1])

    def test_threshold_boundary_is_pass(self):
        result = score_spans(self.rows("html", ["y"] * 4 + ["n"]), self.SHARES)
        self.assertTrue(result["passed"])

    def test_blank_and_other_values_ignored_and_no_labels(self):
        result = score_spans(self.rows("html", ["", "maybe", "  "]), self.SHARES)
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["passed"])
        self.assertEqual(span_report(result), ["No span labels yet — gate not evaluated"])

    def test_fail_report(self):
        result = score_spans(self.rows("html", ["n", "n", "y"]), self.SHARES)
        self.assertIn("FAIL", span_report(result)[-1])


if __name__ == "__main__":
    unittest.main()
