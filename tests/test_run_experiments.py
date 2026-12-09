import unittest
from spam_classifier.run_experiments import filters_with_filler_list, build_filters, CORE_FILTERS, SCENARIOS


class FilterSelectionTest(unittest.TestCase):
    def test_default_returns_core_filters_only(self):
        self.assertEqual(list(filters_with_filler_list([])), CORE_FILTERS)

    def test_all_variants_returns_every_variant(self):
        names = list(filters_with_filler_list([], all_variants=True))
        self.assertEqual(len(names), 8)
        self.assertTrue(set(CORE_FILTERS) <= set(names))
        self.assertIn("word_scores_cleaned", names)

    def test_build_filters_passes_flag_to_every_scenario(self):
        self.assertTrue(all(list(f) == CORE_FILTERS for f in build_filters()))
        self.assertTrue(all(len(f) == 8 for f in build_filters(all_variants=True)))

    def test_build_filters_has_one_set_per_scenario(self):
        self.assertEqual(len(build_filters()), len(SCENARIOS))




class AblationScopeTest(unittest.TestCase):
    def test_ablation_runs_every_scenario_and_seed(self):
        from unittest import mock
        import spam_classifier.run_experiments as rx
        with mock.patch.object(rx, "run_all_seeds") as run_all, \
             mock.patch.object(rx, "load_emails_from_enron", return_value=[]), \
             mock.patch.object(rx, "load_emails_from_spamassasin_dataset", return_value=[]), \
             mock.patch.object(rx, "load_emails_from_ling_spam", return_value=[]), \
             mock.patch("sys.argv", ["run_experiments", "--artifact-ablation"]):
            rx.main()
        kwargs = run_all.call_args.kwargs
        self.assertTrue(kwargs["artifact_ablation"])
        self.assertNotIn("seeds", kwargs)      # default SEEDS
        self.assertNotIn("scenarios", kwargs)  # every scenario

    def test_run_seed_restricts_to_given_scenarios(self):
        from unittest import mock
        import spam_classifier.run_experiments as rx
        from spam_classifier.dataset import Email
        corpora = {c: [Email(subject="", message=f"{c} mail {i}", is_spam=i % 2 == 0) for i in range(10)]
                   for c in ["enron", "spamassassin", "ling"]}
        with mock.patch.object(rx, "run_experiments", return_value={}) as run:
            rows = rx.run_seed(corpora, 1, save_vocab=False, scenarios=["enron", "ling"])
        self.assertEqual(set(rows), {"enron", "ling"})
        self.assertEqual(run.call_count, 2)


if __name__ == "__main__":
    unittest.main()
