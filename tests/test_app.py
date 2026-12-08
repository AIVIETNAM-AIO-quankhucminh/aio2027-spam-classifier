"""SC-7 tests use a small local dataset; no raw data or network is required."""

import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

import app
from spam_classifier.dataset import Email, split_emails
from spam_classifier.dataset.loading import load_emails_from_csv, load_emails_from_enron
from spam_classifier.evaluation.report import results_table
from spam_classifier.run_experiments import build_filters, run_experiments


class StreamlitAppTest(unittest.TestCase):
    def setUp(self):
        st.cache_resource.clear()
        st.cache_data.clear()
        self.emails = [
            Email(subject=f"Offer {i}", message="free money prize shared", is_spam=True)
            for i in range(10)
        ] + [
            Email(subject=f"Agenda {i}", message="meeting budget schedule shared")
            for i in range(10)
        ]
        self.loader = patch("app.load_emails_from_enron", return_value=self.emails)
        self.load_mock = self.loader.start()
        self.addCleanup(self.loader.stop)
        self.addCleanup(st.cache_resource.clear)
        self.addCleanup(st.cache_data.clear)

    def start_app(self):
        with redirect_stderr(StringIO()):
            page = AppTest.from_string("import app\napp.main()").run()
        self.assertEqual(list(page.exception), [])
        return page

    def submit(self, page, subject="", body=""):
        page.text_input[0].set_value(subject)
        page.text_area[0].set_value(body)
        with redirect_stderr(StringIO()):
            page.button[0].click().run()
        self.assertEqual(list(page.exception), [])
        return {metric.label: metric.value for metric in page.metric}

    def test_detectors_use_the_experiment_split_and_are_cached(self):
        train, test = split_emails(self.emails)
        with redirect_stderr(StringIO()):
            (detector,) = app.load_detectors()
            self.assertIs(app.load_detectors()[0], detector)
        filters_enron, _, _ = build_filters()
        expected = filters_enron["word_scores_cleaned"]
        expected.fit(train)
        self.assertEqual(detector.spam_counts, expected.spam_counts)
        self.assertEqual(detector.normal_counts, expected.normal_counts)
        self.assertEqual(len(train) + len(test), len(self.emails))
        self.load_mock.assert_called_once()

    def test_spam_normal_and_empty_email_with_percentage_confidence(self):
        page = self.start_app()
        for subject, body, verdict in [
            ("", "free money prize", "Spam"),
            ("", "meeting budget schedule", "Not spam"),
            ("", "", "Not spam"),
            ("", "unseenword", "Not spam"),
            ("free money prize", "", "Spam"),
        ]:
            with self.subTest(subject=subject, body=body):
                metrics = self.submit(page, subject, body)
                self.assertEqual(metrics["Verdict"], verdict)
                self.assertTrue(metrics["Confidence"].endswith("%"))
                self.assertGreaterEqual(float(metrics["Confidence"][:-1]), 0)
                self.assertLessEqual(float(metrics["Confidence"][:-1]), 100)
                self.assertFalse(page.session_state["demo_email"].is_spam)
        self.load_mock.assert_called_once()

    def test_confidence_uses_score_instead_of_prediction_margin(self):
        page = self.start_app()
        metrics = self.submit(page, body="shared")
        self.assertEqual(metrics, {"Verdict": "Not spam", "Confidence": "50.0%"})

    def test_report_matches_experiments_and_preserves_demo_on_rerun(self):
        page = self.start_app()
        train, test = split_emails(self.emails)
        filters_enron, _, _ = build_filters()
        with redirect_stderr(StringIO()):
            expected = run_experiments(filters_enron, train, {"enron_test": test}, export_dir=None)
        pd.testing.assert_frame_equal(
            page.dataframe[3].value, pd.DataFrame(results_table(expected)),
        )
        stats = page.dataframe[0].value
        self.assertEqual(stats.loc["Full (deduplicated)", "num_emails"], 20)
        self.assertEqual(stats.loc["Train", "num_emails"], 16)
        self.assertEqual(stats.loc["Test", "num_emails"], 4)
        metrics = self.submit(page, body="free money prize")
        pd.testing.assert_frame_equal(
            page.dataframe[0].value,
            pd.DataFrame(
                [(word, f"{score:.1%}") for word, score in
                 app.load_detectors()[0].top_spam_words(Email(message="free money prize"))],
                columns=["Word", "Spam score"],
            ),
        )
        with patch("app.run_experiments", side_effect=AssertionError("report was not cached")):
            page.selectbox[0].select("always_not_spam").run()
        self.assertEqual(list(page.exception), [])
        self.assertEqual({m.label: m.value for m in page.metric}, metrics)

    def test_missing_csv_shows_actionable_error_and_stops(self):
        self.load_mock.side_effect = FileNotFoundError(
            "Email CSV not found. Save it as data/raw/enron_spam_data.csv."
        )
        page = self.start_app()
        self.assertIn("data/raw/enron_spam_data.csv", page.error[0].value)
        self.assertEqual(len(page.button), 0)
        self.assertEqual(len(page.dataframe), 0)


class DemoDatasetTest(unittest.TestCase):
    def test_missing_enron_csv_has_setup_instructions(self):
        with patch("spam_classifier.dataset.loading.ENRON_DATA_PATH", "missing-sc7.csv"):
            with self.assertRaisesRegex(FileNotFoundError, "README.md"):
                load_emails_from_enron()

    def test_csv_blank_subject_and_body_are_empty_strings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "emails.csv"
            path.write_text("Subject,Message,Spam/Ham\n,,ham\n", encoding="utf-8")
            (email,) = load_emails_from_csv(str(path))
        self.assertEqual(email.subject, "")
        self.assertEqual(email.message, "")
        self.assertFalse(email.is_spam)
