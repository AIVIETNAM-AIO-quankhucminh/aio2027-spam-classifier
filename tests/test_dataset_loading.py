import unittest
import datetime

from spam_classifier.dataset.email_message import Email
from spam_classifier.dataset.loading import _flatten_body, load_emails_from_enron, split_emails

class DatasetLoadingTest(unittest.TestCase):
    def test_load_emails(self):
        emails = load_emails_from_enron("tests/test_data/emails.csv")
        self.assertEqual(len(emails), 8)
        self.assertEqual(emails[0].subject, "Hello")
        self.assertEqual(emails[0].message, "How are you?")
        self.assertFalse(emails[0].is_spam)
        self.assertEqual(emails[0].date, datetime.datetime(2026, 11, 20))
        self.assertEqual(emails[1].subject, "Win a free iPhone!")
        self.assertEqual(emails[1].message, "Click here to claim your prize.")
        self.assertTrue(emails[1].is_spam)
        self.assertEqual(emails[1].date, datetime.datetime(2026, 11, 21))
        self.assertEqual(emails[2].subject, "Meeting Reminder")
        self.assertEqual(emails[2].message, "Don't forget our meeting tomorrow.")
        self.assertFalse(emails[2].is_spam)
        self.assertEqual(emails[2].date, datetime.datetime(2026, 11, 22))

    def test_load_emails_without_subject(self):
        emails = load_emails_from_enron("tests/test_data/emails.csv", with_subject=False)
        self.assertTrue(emails)
        self.assertTrue(all(e.subject == "" for e in emails))
        self.assertEqual(emails[0].message, "How are you?")

    def test_split_emails(self):
        emails = load_emails_from_enron("tests/test_data/emails.csv")
        train_emails, test_emails = split_emails(emails, test_ratio=0.5, seed=42)
        self.assertEqual(len(train_emails), 4)
        self.assertEqual(len(test_emails), 4)

    def test_flatten_body(self):
        self.assertEqual(_flatten_body("plain body"), "plain body")
        self.assertEqual(_flatten_body(["a", ["b", ""], [["c"]]]), "a\nb\n\nc")
        self.assertEqual(_flatten_body(None), "")
