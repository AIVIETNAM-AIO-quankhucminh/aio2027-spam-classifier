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


if __name__ == "__main__":
    unittest.main()
