import unittest

from spam_classifier.dataset.email_message import Email
from spam_classifier.filters.word_score_filter import WordScoreFilter
from spam_classifier.preprocessing.preprocessor import Preprocessor
from tests.worked_example import make_new_email, make_train_emails


class WordScoreFilterTest(unittest.TestCase):
    def test_worked_example(self):
        spam_filter = WordScoreFilter(Preprocessor([]))
        spam_filter.fit(make_train_emails())

        # 11 spam words, 10 normal words. free and money score 1, meeting 0, and
        # your (1 spam, 1 normal) scores (1/11) / (1/11 + 1/10) = 10/21; "for" is unknown.
        self.assertAlmostEqual(spam_filter.score(make_new_email()), (2 + 10 / 21) / 4)
        self.assertTrue(spam_filter.predict(make_new_email())[0])

    def test_email_with_only_unknown_words_is_not_spam(self):
        spam_filter = WordScoreFilter(Preprocessor([]))
        spam_filter.fit(make_train_emails())

        self.assertFalse(spam_filter.predict(Email("", "zebra"))[0])

    def test_score_ignores_class_balance(self):
        # One spam email, three normal ones: "hello" is as common in each class, so it is neutral.
        emails = [Email("", "hello offer", True)] + [Email("", "hello meeting", False)] * 3
        spam_filter = WordScoreFilter(Preprocessor([]))
        spam_filter.fit(emails)

        self.assertAlmostEqual(spam_filter.word_score(1, 3), 0.5)
        self.assertAlmostEqual(spam_filter.score(Email("", "hello")), 0.5)

    def test_top_spam_words(self):
        spam_filter = WordScoreFilter(Preprocessor([]))
        spam_filter.fit(make_train_emails())

        top_words = spam_filter.top_spam_words(make_new_email(), k=2)

        # "free" and "money" both score 1.0, so either order is fine.
        self.assertEqual(sorted(top_words), [("free", 1.0), ("money", 1.0)])
