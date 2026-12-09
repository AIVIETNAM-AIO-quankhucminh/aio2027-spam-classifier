import random
import string
import time
import unittest

import _artifact_reference as ref
from spam_classifier.preprocessing import artifact_preprocessor as new
from spam_classifier.preprocessing.artifact_preprocessor import ArtifactPreprocessor, is_artifact_token

HTML = ["<p>", "</p>", "<b>bold</b>", "<a href=\"http://x.com/a?b=1\">link</a>", "<br/>", "<!-- note -->",
        "<style>p {color:red}</style>", "<script>var a1 = 2;</script>", "&nbsp;", "&amp;", "&#169;", "&lt;tag&gt;",
        "<DIV CLASS=x>", "a < b", "fish & chips", "<", "&", "<p", "&bogus;"]
FOOTERS = ["_______________________________________________\nFoo mailing list\nfoo@lists.example.org\nhttp://lists.example.org/mailman/listinfo/foo",
           "Mailing List", "https://x.org/mailman/options/foo", "see list-info page", "listinfo", "LISTINFO here",
           "To unsubscribe from this group, send an email to: foo-unsubscribe@yahoogroups.com",
           "Yahoo! Groups Sponsor", "yahoo groups links", "Your use of Yahoo! Groups is subject to the Yahoo! Terms of Service",
           "To unsubscribe, send mail to majordomo@x.org with 'unsubscribe foo' in the body of the message",
           "send an email to x with unsubscribe in the message", "signoff foo listserv@x.edu", "unsubscribe x majordomo@y.org",
           "subscribe", "unsubscribe", "in the body", "to unsubscribe"]
HEADERS = ["-----Original Message-----", "---- Forwarded Message ----", "----- Forwarded by John Smith/HOU/ECT on 01/02/2000 -----",
           "Begin forwarded message:", "From: Bob <bob@x.com>", "From : bob", "Sent: Monday, May 1, 2000", "To: a@b.com Cc: c@d.com",
           "> To: someone", "Subject: Re: FW: Hello there", "subject : re : fwd : offer", "Reply - To: x", "Message - ID: <1@x>",
           "Date: Tue, 2 Jan 2001", "John Smith/HOU/ECT@ECT", "name / hou / ect @ ect", "a/b@c", "see x / y", "mail @ home",
           "subject", "date", "to:", ":"]
URLS = ["http://www.example.com/a/b?c=1", "https://x.org", "HTTP://X.ORG/Path", "ftp://files.x.org/a", "www.example.com", "WWW . example . com",
        "http : / / www . x . org / a", "www . x . org / a b", "visit example.com/page now", "a.b.cc/x", "jdoe@univ.edu", "jdoe @ univ . edu",
        "J.Doe+tag@Mail.Example.COM", "foo@bar", "x . The", "end . The next", "host:8080", "http://a.b:80/x", "and/or", "1/2", "@", "/", "www"]
WORDS = ["hello", "world", "free", "money", "offer", "the", "and", "don't", "it's", "O'Neil", "cheap", "viagra", "meeting", "click", "now"]
ALNUM = ["abc123", "mp3", "x9z", "3d", "B2B", "a1b2c3", "007bond", "2nd", "COVID19", "h2o"]
HASHY = ["xkcdpqrstv", "bcdfghjklmnp", "BCDFGHJKLMNPQ", "qwrtpsdfgh", "zzzzzzzzzz", "rhythmsxyz"]
NUMS = ["12", "3", "2000", "007", "1,000", "3.14", "99999999999"]
SEPS = [" ", "  ", "\n", "\n\n", "\t", " ", " ", ". ", ", "]
UNICODE = ["café", "naïve", "ſubscribe", "Kelvin", "İinfo", "²", "٣٤", "中文", "x²y", "ab٣"]
POOLS = [HTML, FOOTERS, HEADERS, URLS, WORDS, WORDS, WORDS, ALNUM, HASHY, NUMS, UNICODE]


def random_text(rng):
    parts = []
    for _ in range(rng.randint(0, 25)):
        piece = rng.choice(rng.choice(POOLS))
        if rng.random() < 0.3:
            piece = piece.upper() if rng.random() < 0.5 else piece.lower()
        parts.append(piece)
        parts.append(rng.choice(SEPS))
    return "".join(parts)


def random_token(rng):
    kind = rng.random()
    alphabet = rng.choice([string.ascii_lowercase, string.ascii_letters, string.digits, string.ascii_lowercase + string.digits,
                           "bcdfghjklmnpqrstvwxz", "bcdfghjklmnpqrstvwxz0", "aeiouy", "abcé²٣", "bcdfgé", "<>num"])
    n = rng.randint(0, 16)
    token = "".join(rng.choice(alphabet) for _ in range(n))
    if kind < 0.05:
        return "<num>"
    if kind < 0.1:
        return rng.choice(["a\n1", "1\nb", "\n", "BCDFGHJKLM", "bcdfghjklm", "bcdfghjkly"])
    return token


def make_corpus(n, seed):
    rng = random.Random(seed)
    return [random_text(rng) for _ in range(n)]


def existing_inputs():
    inputs = ["", " ", "plain words 42 here", "<p>only</p> x9z", "&nbsp;"]
    from test_artifact_spans import CleanWithSpansTest
    inputs.append(CleanWithSpansTest.TEXT)
    return inputs


class EquivalenceTest(unittest.TestCase):
    def setUp(self):
        new._artifact_tokens.cache_clear()

    def test_tokens_match_reference(self):
        old = ref.ArtifactPreprocessor([])
        pre = ArtifactPreprocessor([])
        for text in existing_inputs() + make_corpus(6000, seed=1):
            self.assertEqual(pre.tokenize_text(text), old.tokenize_text(text), repr(text))

    def test_cleaned_text_and_spans_match_reference(self):
        for text in existing_inputs() + make_corpus(3000, seed=2):
            self.assertEqual(new.clean_with_spans(text), ref.clean_with_spans(text), repr(text))

    def test_each_cleaning_step_matches_reference(self):
        for text in make_corpus(3000, seed=3):
            for name in ("strip_html", "strip_footers", "strip_forwarded_headers", "strip_urls_emails"):
                self.assertEqual(getattr(new, name)(text), getattr(ref, name)(text), (name, text))
                self.assertEqual(getattr(new, name)(text, []), getattr(ref, name)(text, []), (name, text))

    def test_removed_words_and_min_length_match_reference(self):
        rng = random.Random(4)
        for text in make_corpus(1500, seed=5):
            removed = rng.sample(WORDS + ["abc123", "num", "hello"], 4)
            min_length = rng.choice([0, 1, 2, 3])
            self.assertEqual(ArtifactPreprocessor(removed, min_length).tokenize_text(text),
                             ref.ArtifactPreprocessor(removed, min_length).tokenize_text(text), repr(text))

    def test_is_artifact_token_matches_reference(self):
        rng = random.Random(6)
        tokens = [random_token(rng) for _ in range(30000)] + ["", "<num>", "mp3", "xyz123", "abc", "bcdfghjklm", "A1", "1a"]
        for token in tokens:
            self.assertEqual(is_artifact_token(token), ref.is_artifact_token(token), repr(token))


class CacheTest(unittest.TestCase):
    def setUp(self):
        new._artifact_tokens.cache_clear()

    def test_same_text_twice_equal(self):
        pre = ArtifactPreprocessor([])
        text = "<p>Hello world</p> abc123 free money http://x.com/a"
        first = pre.tokenize_text(text)
        self.assertEqual(first, ["hello", "world", "free", "money"])
        self.assertEqual(pre.tokenize_text(text), first)
        self.assertGreaterEqual(new._artifact_tokens.cache_info().hits, 1)

    def test_mutating_result_does_not_affect_next_call(self):
        for removed in ([], ["the"]):
            pre = ArtifactPreprocessor(removed)
            first = pre.tokenize_text("the offer is cheap")
            expected = list(first)
            first.append("junk")
            first[0] = "changed"
            self.assertEqual(pre.tokenize_text("the offer is cheap"), expected)

    def test_instances_with_different_removed_words(self):
        text = "the cheap offer and the 42 deal"
        self.assertEqual(ArtifactPreprocessor([]).tokenize_text(text), ["the", "cheap", "offer", "and", "the", "<num>", "deal"])
        self.assertEqual(ArtifactPreprocessor(["the"]).tokenize_text(text), ["cheap", "offer", "and", "<num>", "deal"])
        self.assertEqual(ArtifactPreprocessor(["the", "and", "cheap"]).tokenize_text(text), ["offer", "<num>", "deal"])
        self.assertEqual(ArtifactPreprocessor([]).tokenize_text(text), ["the", "cheap", "offer", "and", "the", "<num>", "deal"])

    def test_min_length_is_part_of_the_key(self):
        text = "a bb ccc"
        self.assertEqual(ArtifactPreprocessor([], 2).tokenize_text(text), ["bb", "ccc"])
        self.assertEqual(ArtifactPreprocessor([], 3).tokenize_text(text), ["ccc"])


def make_prose_corpus(n, seed):
    """Mostly plain prose with the odd URL, header or alphanumeric token: closer to real mail than make_corpus."""
    rng = random.Random(seed)
    corpus = []
    for _ in range(n):
        words = [rng.choice(WORDS) if rng.random() < 0.97 else rng.choice(ALNUM + NUMS) for _ in range(rng.randint(150, 400))]
        text = " ".join(words)
        if rng.random() < 0.3:
            text += " " + rng.choice(URLS)
        if rng.random() < 0.2:
            text += "\n" + rng.choice(HEADERS)
        corpus.append(text)
    return corpus


class BenchmarkTest(unittest.TestCase):
    def test_print_timing(self):
        for name, corpus in (("mixed", make_corpus(2000, seed=7)), ("prose", make_prose_corpus(500, seed=8))):
            new._artifact_tokens.cache_clear()
            old_pre, pre = ref.ArtifactPreprocessor([]), ArtifactPreprocessor([])

            def timed(fn):
                start = time.perf_counter()
                for text in corpus:
                    fn(text)
                return (time.perf_counter() - start) / len(corpus) * 1000

            old_ms, cold_ms, warm_ms = timed(old_pre.tokenize_text), timed(pre.tokenize_text), timed(pre.tokenize_text)
            print(f"\nartifact tokenize ms/text ({name}): reference {old_ms:.3f}, new uncached {cold_ms:.3f} "
                  f"({old_ms / cold_ms:.1f}x), new cached {warm_ms:.4f} ({old_ms / warm_ms:.0f}x)")


if __name__ == "__main__":
    unittest.main()
