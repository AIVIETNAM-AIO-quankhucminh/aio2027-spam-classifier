"""SC-7 integration tests use small emails and the team's committed reports."""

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
from spam_classifier.evaluation.report import results_table, summarize_seeds
from spam_classifier.run_experiments import SCENARIOS, build_filters, run_experiments


class StreamlitAppTest(unittest.TestCase):
    def setUp(self):
        st.cache_resource.clear()
        st.cache_data.clear()
        csv_path = patch("app.ENRON_CSV", Path(__file__).parent / "test_data/emails.csv")
        csv_path.start()
        self.addCleanup(csv_path.stop)
        self.emails = [
            Email(message=f"free money prize shared offer{i}", is_spam=True)
            for i in range(10)
        ] + [
            Email(message=f"meeting budget schedule shared agenda{i}")
            for i in range(10)
        ]
        self.loader = patch("app.load_emails_from_enron", return_value=self.emails)
        self.load_mock = self.loader.start()
        self.addCleanup(self.loader.stop)
        self.addCleanup(st.cache_resource.clear)
        self.addCleanup(st.cache_data.clear)

    def start_app(self):
        with redirect_stderr(StringIO()):
            page = AppTest.from_string("import app\napp.main()", default_timeout=30).run()
        self.assertEqual(list(page.exception), [])
        return page

    def submit(self, page, subject="", body=""):
        page.text_input[0].set_value(subject)
        page.text_area[0].set_value(body)
        with redirect_stderr(StringIO()):
            page.button[0].click().run()
        self.assertEqual(list(page.exception), [])
        return [metric.value for metric in page.metric]

    def test_detectors_use_current_cli_split_and_both_are_cached(self):
        train, _ = split_emails(self.emails, seed=app.DEMO_SEED)
        with redirect_stderr(StringIO()):
            detectors = app.load_detectors()
            self.assertIs(app.load_detectors(), detectors)
        expected = build_filters(all_variants=True)[0]
        for detector, name in zip(detectors, ("word_scores_cleaned", "naive_bayes_cleaned")):
            expected[name].fit(train)
            self.assertEqual(detector.spam_counts, expected[name].spam_counts)
            self.assertEqual(detector.normal_counts, expected[name].normal_counts)
        self.load_mock.assert_called_once_with(str(app.ENRON_CSV), with_subject=False)

    def test_spam_normal_empty_unknown_and_subject_only(self):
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
                self.assertEqual(metrics[::2], [verdict, verdict])
                for confidence in metrics[1::2]:
                    self.assertTrue(confidence.endswith("%"))
                    self.assertGreaterEqual(float(confidence[:-1]), 0)
                    self.assertLessEqual(float(confidence[:-1]), 100)
                self.assertFalse(page.session_state["demo_email"].is_spam)
        self.load_mock.assert_called_once()

    def test_confidence_uses_probability_instead_of_margin_or_log_odds(self):
        page = self.start_app()
        self.assertEqual(self.submit(page, body="shared"),
                         ["Not spam", "50.0%", "Not spam", "50.0%"])

    def test_local_report_matches_runner_and_is_cached_without_mutating_demo(self):
        page = self.start_app()
        before = self.submit(page, body="free money prize")
        version = app.file_version([app.ENRON_CSV])
        word_filter = app.load_detectors(version)[0]
        original_counts = word_filter.spam_counts.copy()
        train, test = split_emails(self.emails, seed=app.DEMO_SEED)
        with redirect_stderr(StringIO()):
            expected = run_experiments(
                build_filters(all_variants=True)[0], train, {"enron_test": test},
                scenario="enron", save_vocab=False,
            )
            page.button[1].click().run()
        self.assertEqual(list(page.exception), [])
        pd.testing.assert_frame_equal(page.dataframe[-1].value, pd.DataFrame(results_table(expected)))
        self.assertEqual(word_filter.spam_counts, original_counts)
        with patch("app.run_experiments", side_effect=AssertionError("report was not cached")):
            page.selectbox(key="local_detector").select("naive_bayes_cleaned").run()
        self.assertEqual(list(page.exception), [])
        self.assertEqual([m.value for m in page.metric], before)
        pd.testing.assert_frame_equal(
            page.dataframe[0].value,
            pd.DataFrame([(word, f"{score:.1%}") for word, score in
                          word_filter.top_spam_words(Email(message="free money prize"))],
                         columns=["Word", "Spam score"]),
        )

    def test_saved_summaries_and_seed_rows_match_files_for_all_scenarios(self):
        with patch("app.run_experiments", side_effect=AssertionError("must be opt-in")):
            page = self.start_app()
            for scenario, _ in SCENARIOS:
                page.selectbox(key="scenario").select(scenario).run()
                self.assertEqual(list(page.exception), [])
                pd.testing.assert_frame_equal(
                    page.dataframe[3].value,
                    pd.read_csv(app.RESULTS_DIR / "summary" / f"summary_{scenario}.csv"),
                )
                actual = page.dataframe[4].value.reset_index(drop=True)
                expected = pd.read_csv(app.RESULTS_DIR / "raw" / f"results_{scenario}.csv").iloc[[0]]
                pd.testing.assert_frame_equal(actual, expected.reset_index(drop=True))
        stats = page.dataframe[0].value
        self.assertEqual(stats.loc["Full (deduplicated)", "num_emails"], 20)
        self.assertEqual(stats.loc["Train", "num_emails"], 16)
        self.assertEqual(stats.loc["Test", "num_emails"], 4)

    def test_saved_selectors_and_charts_preserve_demo(self):
        page = self.start_app()
        before = self.submit(page, body="free money prize")
        page.selectbox(key="saved_seed").select(5).run()
        page.selectbox(key="saved_detector").select("naive_bayes_keep_all").run()
        page.selectbox(key="saved_test_set").select("ling_spam_test").run()
        for chart in page.selectbox(key="chart").options:
            page.selectbox(key="chart").select(chart).run()
            self.assertEqual(list(page.exception), [])
        self.assertEqual([m.value for m in page.metric], before)
        row = page.dataframe[5].value.iloc[0]
        self.assertEqual(row["seed"], 5)
        self.assertEqual(row["detector_name"], "naive_bayes_keep_all")
        self.assertEqual(row["test_set"], "ling_spam_test")

    def test_missing_csv_shows_actionable_error_and_stops(self):
        with patch("app.ENRON_CSV", Path("missing-sc7.csv")):
            page = self.start_app()
        self.assertIn("data/raw/enron_spam_data.csv", page.error[0].value)
        self.assertIn("README.md", page.error[0].value)
        self.assertEqual(len(page.button), 0)
        self.assertEqual(len(page.dataframe), 0)

    def test_missing_saved_artifacts_still_allows_demo_and_local_report(self):
        with tempfile.TemporaryDirectory() as directory, patch("app.RESULTS_DIR", Path(directory)):
            page = self.start_app()
            self.assertIn("No exported summary", page.info[0].value)
            self.assertEqual(self.submit(page, body="free money prize")[::2], ["Spam", "Spam"])
            page.button[1].click().run()
            self.assertEqual(list(page.exception), [])
            self.assertEqual(len(page.dataframe[-1].value), 8)

    def test_data_change_invalidates_fitted_detector_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "version.csv"
            path.write_text("first", encoding="utf-8")
            first_version = app.file_version([path])
            first = app.load_detectors(first_version)
            path.write_text("updated dataset", encoding="utf-8")
            second = app.load_detectors(app.file_version([path]))
        self.assertIsNot(first[0], second[0])
        self.assertEqual(self.load_mock.call_count, 2)


class SavedArtifactsTest(unittest.TestCase):
    def test_committed_summaries_match_raw_five_seed_results(self):
        for scenario, _ in SCENARIOS:
            with self.subTest(scenario=scenario):
                raw = pd.read_csv(app.RESULTS_DIR / "raw" / f"results_{scenario}.csv")
                self.assertEqual(sorted(raw["seed"].unique()), [1, 2, 3, 4, 5])
                expected = pd.DataFrame(summarize_seeds(raw.to_dict("records")))
                summary = pd.read_csv(app.RESULTS_DIR / "summary" / f"summary_{scenario}.csv")
                pd.testing.assert_frame_equal(summary, expected, atol=1e-12, rtol=1e-12)
