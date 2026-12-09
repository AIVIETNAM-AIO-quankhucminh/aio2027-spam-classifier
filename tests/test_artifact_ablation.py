import unittest
from collections import Counter

from spam_classifier.dataset import Email
from spam_classifier.preprocessing import Preprocessor, ArtifactPreprocessor
from spam_classifier.preprocessing.artifact_preprocessor import (
    strip_html, strip_footers, strip_urls_emails, is_artifact_token)
from spam_classifier.artifact_ablation import frequency_matched_control, count_tokens
from spam_classifier.run_detector_gate import score_detector
from spam_classifier.run_experiments import ablation_filters, CORE_FILTERS


def words(text):
    return text.split()


class StripHtmlTest(unittest.TestCase):
    def test_tags_and_attributes_removed(self):
        out = strip_html('<td width="50" bgcolor="#fff"><a href="http://x.com">click</a> here</td>')
        self.assertEqual(words(out), ["click", "here"])

    def test_style_script_and_comments_removed(self):
        out = strip_html("<style>p {color: red}</style><script>var a = 1;</script><!-- hidden -->visible")
        self.assertEqual(words(out), ["visible"])

    def test_entities_removed_or_decoded(self):
        self.assertEqual(words(strip_html("a&nbsp;b &amp; c &#65;")), ["a", "b", "&", "c", "A"])

    def test_malformed_html_does_not_raise(self):
        out = strip_html("<div<p>text <b>bold <unclosed")
        self.assertIn("text", out)
        self.assertIn("bold", out)

    def test_plain_text_with_angle_bracket_unchanged(self):
        self.assertEqual(strip_html("if a < b then c"), "if a < b then c")
        self.assertEqual(strip_html("no markup here"), "no markup here")


class StripFootersTest(unittest.TestCase):
    def test_mailman_footer(self):
        text = ("Real body text.\n_______________________________________________\n"
                "dev mailing list\ndev@lists.example.org\nhttp://lists.example.org/mailman/listinfo/dev\n")
        out = strip_footers(text)
        self.assertIn("Real body text.", out)
        for gone in ("mailing", "mailman", "listinfo", "lists.example.org"):
            self.assertNotIn(gone, out)

    def test_yahoo_groups_footer(self):
        out = strip_footers("See you soon.\nTo unsubscribe from this group, send an email to:\n"
                            "foo-unsubscribe@yahoogroups.com\nYahoo! Groups Links\n")
        self.assertIn("See you soon.", out)
        self.assertNotIn("unsubscribe", out)
        self.assertNotIn("Groups", out)

    def test_listserv_majordomo_footer(self):
        out = strip_footers("Meeting at noon.\nTo unsubscribe, send mail to majordomo@example.org "
                            "with 'unsubscribe' in the body of the message.\nThanks.")
        self.assertIn("Meeting at noon.", out)
        self.assertIn("Thanks.", out)
        self.assertNotIn("unsubscribe", out)

    def test_plain_text_untouched(self):
        text = "Please send mail to the committee about the mailing of invoices."
        self.assertEqual(strip_footers(text), text)


class StripUrlsEmailsTest(unittest.TestCase):
    def test_plain_urls_and_emails(self):
        out = strip_urls_emails("see https://a.com/x?y=1 and www.b.org or c.net/p mail bob@mail.example.com now")
        self.assertEqual(words(out), ["see", "and", "or", "mail", "now"])

    def test_spaced_ling_forms(self):
        out = strip_urls_emails("visit http : / / www . let . rug . nl / linguistics / events today "
                                "or write jdoe @ univ . edu please")
        self.assertEqual(words(out), ["visit", "today", "or", "write", "please"])

    def test_ordinary_prose_with_periods_kept(self):
        text = "this is the end . The next sentence starts here . Another one follows ."
        self.assertEqual(strip_urls_emails(text), text)

    def test_sentence_end_after_spaced_url_kept(self):
        out = strip_urls_emails("go to http : / / www . x . org . Next we continue")
        self.assertEqual(words(out), ["go", "to", ".", "Next", "we", "continue"])


class IsArtifactTokenTest(unittest.TestCase):
    def test_cases(self):
        self.assertTrue(is_artifact_token("xyz123"))
        self.assertTrue(is_artifact_token("mp3"))
        self.assertTrue(is_artifact_token("a3f9c2"))
        self.assertTrue(is_artifact_token("bcdfghjklm"))
        self.assertFalse(is_artifact_token("<num>"))
        self.assertFalse(is_artifact_token("hello"))
        self.assertFalse(is_artifact_token("bcdfg"))  # no vowels but too short to be hash-like


class ArtifactPreprocessorTest(unittest.TestCase):
    def test_end_to_end(self):
        email = Email(message='<td width="5">Hello&nbsp;world</td> visit http://x.com/a call 555 '
                              'id xyz123 bcdfghjklm\n_____\ndev mailing list\nhttp://l.org/mailman/listinfo/dev')
        self.assertEqual(ArtifactPreprocessor([]).tokenize(email), ["hello", "world", "visit", "call", "<num>", "id"])

    def test_removed_words_and_same_interface(self):
        email = Email(subject="Offer", message="the cheap offer")
        self.assertEqual(ArtifactPreprocessor(["the"]).tokenize(email), ["offer", "cheap", "offer"])
        self.assertEqual(ArtifactPreprocessor([]).removed_words, set())

    def test_plain_text_matches_base_preprocessor(self):
        email = Email(message="Plain words only, 42 of them.")
        self.assertEqual(ArtifactPreprocessor([]).tokenize(email), Preprocessor([]).tokenize(email))


class FrequencyMatchedControlTest(unittest.TestCase):
    def setUp(self):
        self.emails = [Email(message=" ".join([f"w{chr(97 + i)}" * 2] * (1 + i % 4))) for i in range(30)]
        self.emails += [Email(message=" ".join([f"junk{i}x1"] * (1 + i % 4))) for i in range(5)]

    def test_per_bin_counts_match_and_removed_never_sampled(self):
        base = count_tokens(Preprocessor([]), self.emails)
        removed = set(base) - set(count_tokens(ArtifactPreprocessor([]), self.emails))
        self.assertTrue(removed)
        control, stats = frequency_matched_control(self.emails, 1, "enron")
        self.assertFalse(removed & set(control))
        bins = lambda toks: Counter(base[t].bit_length() - 1 for t in toks)
        if stats["shortfall"] == 0:
            self.assertEqual(bins(control), bins(removed))
        self.assertEqual(stats["n_removed_vocab"], len(removed))
        self.assertEqual(stats["n_control_vocab"], len(control))
        self.assertEqual(stats["n_control_vocab"] + stats["shortfall"], len(removed))

    def test_deterministic_and_varies_by_seed_and_scenario(self):
        clean = " ".join(f"tok{chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(100))
        emails = [Email(message=clean + " " + " ".join(f"zz{i}" for i in range(20)))]
        a = frequency_matched_control(emails, 1, "enron")
        self.assertEqual(a, frequency_matched_control(emails, 1, "enron"))
        self.assertNotEqual(a[0], frequency_matched_control(emails, 2, "enron")[0])
        self.assertNotEqual(a[0], frequency_matched_control(emails, 1, "ling")[0])

    def test_shortfall_when_bin_lacks_candidates(self):
        emails = [Email(message="abc1 abc2 abc3 clean")]  # 3 removed tokens, one candidate in the same bin
        control, stats = frequency_matched_control(emails, 1, "enron")
        self.assertEqual(control, ["clean"])
        self.assertEqual(stats["shortfall"], 2)

    def test_occurrence_shares(self):
        emails = [Email(message="abc1 abc1 clean clean")]
        control, stats = frequency_matched_control(emails, 1, "enron")
        self.assertAlmostEqual(stats["artifact_occurrence_share"], 0.5)
        self.assertEqual(stats["n_control_vocab"], len(control))


class AblationFiltersTest(unittest.TestCase):
    def test_builds_seven_filters(self):
        filters = ablation_filters(["foo"])
        self.assertEqual(list(filters), [
            "always_not_spam", "word_scores", "naive_bayes_keep_all",
            "word_scores_no_artifacts", "naive_bayes_no_artifacts",
            "word_scores_random_control", "naive_bayes_random_control"])
        self.assertIsInstance(filters["word_scores_no_artifacts"].preprocessor, ArtifactPreprocessor)
        self.assertEqual(filters["naive_bayes_random_control"].preprocessor.removed_words, {"foo"})
        self.assertEqual(filters["word_scores"].preprocessor.removed_words, set())

    def test_default_core_filters_unchanged(self):
        self.assertEqual(CORE_FILTERS, ["always_not_spam", "word_scores", "naive_bayes_keep_all"])


class DetectorGateTest(unittest.TestCase):
    def test_precision_recall_and_lists(self):
        labeled = [
            {"token": "nbsp", "label": "artifact"},
            {"token": "width", "label": "format_boilerplate"},
            {"token": "href", "label": "artifact"},        # missed
            {"token": "meeting", "label": "topic_generic"},  # false hit
            {"token": "free", "label": "spam_signal"},
            {"token": "skipme", "label": ""},
        ]
        base = Counter({"nbsp": 10, "width": 10, "href": 10, "meeting": 10, "free": 10, "skipme": 5})
        art = Counter({"nbsp": 0, "width": 4, "href": 8, "meeting": 2, "free": 10, "skipme": 0})
        r = score_detector(labeled, base, art)
        self.assertEqual(len(r["rows"]), 5)
        self.assertAlmostEqual(r["precision"], 2 / 3)
        self.assertAlmostEqual(r["recall"], 2 / 3)
        self.assertEqual([x["token"] for x in r["false_hits"]], ["meeting"])
        self.assertEqual([x["token"] for x in r["missed"]], ["href"])
        self.assertEqual(r["n_per_label"]["artifact"], 2)
        self.assertFalse(r["passed"])

    def test_pass_and_unseen_token(self):
        labeled = [{"token": "nbsp", "label": "artifact"}, {"token": "ghost", "label": "artifact"}]
        r = score_detector(labeled, Counter({"nbsp": 4}), Counter())
        self.assertEqual(r["precision"], 1.0)
        self.assertEqual(r["recall"], 0.5)
        self.assertTrue(r["passed"])


if __name__ == "__main__":
    unittest.main()
