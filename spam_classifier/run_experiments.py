from .filters import WordScoreFilter, AlwaysNotSpamFilter, NaiveBayesFilter
from .preprocessing import (Preprocessor, ArtifactPreprocessor, STOPWORDS, FILLER_WORDS_ENRON, FILLER_WORDS_SPAMASSASSIN, FILLER_WORDS_ENRON_SPAMASSASSIN,
                            FILLER_WORDS_ENRON_LING, FILLER_WORDS_LING, FILLER_WORDS_SPAMASSASSIN_LING,
                            FILLER_WORDS_ENRON_SPAMASSASSIN_LING)
from .run_analysis import vocab_path
from .dataset import Email,load_emails_from_enron, split_emails, load_emails_from_spamassasin_dataset, load_emails_from_ling_spam
from .evaluation import Evaluator, results_table, summarize_seeds
from .artifact_ablation import frequency_matched_control
import argparse
from pathlib import Path
from tqdm import tqdm
import pandas as pd

EXPERIMENT_RESULTS_DIR = Path("docs/experiment_results/raw")
SUMMARY_DIR = Path("docs/experiment_results/summary")
ABLATION_RESULTS_DIR = Path("docs/experiment_results/artifact_ablation/raw")
ABLATION_SUMMARY_DIR = Path("docs/experiment_results/artifact_ablation/summary")
SEEDS = [1, 2, 3, 4, 5]
# The ablation is slow, so it runs on single-corpus training only, over fewer seeds.
ABLATION_SEEDS = [1, 2]
ABLATION_SCENARIOS = ["enron", "spamassassin", "ling"]
# (scenario, training corpora): same order as build_filters. A corpus in the training set is
# tested on its 20% split, any other corpus on its full set.
SCENARIOS = [
    ("enron", ["enron"]),
    ("spamassassin", ["spamassassin"]),
    ("enron_spamassassin", ["spamassassin", "enron"]),
    ("enron_ling", ["enron", "ling"]),
    ("ling", ["ling"]),
    ("spamassassin_ling", ["spamassassin", "ling"]),
    ("enron_spamassassin_ling", ["enron", "spamassassin", "ling"]),
]
TEST_SET_NAMES = {"enron": "enron_test", "spamassassin": "spamassassin_test", "ling": "ling_spam_test"}

"""Run with: uv run python -m spam_classifier.run_experiments [--all-variants]"""

# The filters the research compares: a trivial baseline plus both models on the same
# keep-all preprocessing, so only the model differs. --all-variants adds the preprocessing variants.
CORE_FILTERS = ["always_not_spam", "word_scores", "naive_bayes_keep_all"]

def filters_with_filler_list(filler_words: list[str], all_variants: bool = False) -> dict:
    """Return {name: detector} for the results table, changing one thing at a time.

    By default only CORE_FILTERS are returned. With all_variants=True every variant is returned:

    always_not_spam, word_scores, no_stopwords, no_filler_words,
    no_rare_words, word_scores_cleaned, naive_bayes_keep_all, naive_bayes_cleaned.

    filler_words is the training scenario's filler list; no_filler_words,
    word_scores_cleaned and naive_bayes_cleaned remove it.
    """
    keep_all = Preprocessor([])
    no_stopwords = Preprocessor(STOPWORDS)
    no_filler_words = Preprocessor(filler_words)
    cleaned = Preprocessor(STOPWORDS + filler_words)
    filters = {
        "always_not_spam": AlwaysNotSpamFilter(),
        "word_scores": WordScoreFilter(keep_all, 0),
        "no_stopwords": WordScoreFilter(no_stopwords, 0),
        "no_filler_words": WordScoreFilter(no_filler_words, 0),
        "no_rare_words": WordScoreFilter(keep_all, 2),
        "word_scores_cleaned": WordScoreFilter(cleaned, 2),
        "naive_bayes_keep_all": NaiveBayesFilter(keep_all, 0),
        "naive_bayes_cleaned": NaiveBayesFilter(cleaned, 2)
    }
    if all_variants:
        return filters
    return {name: filters[name] for name in CORE_FILTERS}

def ablation_filters(control_words: list[str]) -> dict:
    """Return {name: detector} for the artifact ablation: the keep-all baseline, the same models with
    ArtifactPreprocessor, and with the frequency-matched random control words removed. All use min_count 0."""
    keep_all, no_artifacts, control = Preprocessor([]), ArtifactPreprocessor([]), Preprocessor(control_words)
    return {
        "always_not_spam": AlwaysNotSpamFilter(),
        "word_scores": WordScoreFilter(keep_all, 0),
        "naive_bayes_keep_all": NaiveBayesFilter(keep_all, 0),
        "word_scores_no_artifacts": WordScoreFilter(no_artifacts, 0),
        "naive_bayes_no_artifacts": NaiveBayesFilter(no_artifacts, 0),
        "word_scores_random_control": WordScoreFilter(control, 0),
        "naive_bayes_random_control": NaiveBayesFilter(control, 0),
    }

def build_filters(all_variants: bool = False) -> tuple[dict, ...]:
    """Return one filter dict per training scenario, each using that scenario's filler list:
    Enron, SpamAssassin, Enron + SpamAssassin, Enron + Ling Spam, Ling Spam, SpamAssassin + Ling Spam,
    Enron + SpamAssassin + Ling Spam.
    """
    return (
        filters_with_filler_list(FILLER_WORDS_ENRON, all_variants),
        filters_with_filler_list(FILLER_WORDS_SPAMASSASSIN, all_variants),
        filters_with_filler_list(FILLER_WORDS_ENRON_SPAMASSASSIN, all_variants),
        filters_with_filler_list(FILLER_WORDS_ENRON_LING, all_variants),
        filters_with_filler_list(FILLER_WORDS_LING, all_variants),
        filters_with_filler_list(FILLER_WORDS_SPAMASSASSIN_LING, all_variants),
        filters_with_filler_list(FILLER_WORDS_ENRON_SPAMASSASSIN_LING, all_variants),
    )

def avg_tokens(emails: list, preprocessor) -> float:
    return sum(len(preprocessor.tokenize(e)) for e in emails) / len(emails) if emails else 0.0

def run_experiments(filters: dict, train_emails: list, test_sets: dict, scenario: str, save_vocab: bool = True) -> dict:
    """Fit every detector on train_emails and return {name: metrics dict} on test_emails.

    The no_stopwords vocabulary is saved per scenario (only when that variant is run, i.e.
    with all_variants); run_analysis derives the scenario's filler list from it.
    Pass save_vocab=False to skip saving.
    """
    evaluators = {name: Evaluator(test_emails) for name, test_emails in test_sets.items()}
    results = {}
    progress = tqdm(filters.items(), desc="Experiments", unit="filter")
    for name, filter in progress:
        progress.set_postfix_str(name)
        filter.fit(train_emails)
        vocab = filter.get_vocabulary() if isinstance(filter, WordScoreFilter) else {}
        # NaiveBayesFilter keeps no scored vocabulary; its size is the distinct training words it smooths over.
        vocabulary_size = filter.vocab_size if isinstance(filter, NaiveBayesFilter) else len(vocab)
        if save_vocab and name == "no_stopwords":
            df = pd.DataFrame.from_dict(vocab, orient="index")
            df.index.name = "word"
            df.to_csv(vocab_path(scenario), index=True)

        for test_name, evaluator in evaluators.items():
            metrics = evaluator.evaluate(filter)
            if name not in results:
                results[name] = {}
            results[name][test_name] = metrics
            results[name][test_name].update({
                "vocabulary_size": vocabulary_size,
                "top_spam_words": [entry[0] for entry in list(vocab.items())[:10]],
                "avg_tokens": avg_tokens(test_sets[test_name], filter.preprocessor) if hasattr(filter, 'preprocessor') else 0.0
            })
    return results

def run_seed(corpora: dict, seed: int, save_vocab: bool, all_variants: bool = False,
             artifact_ablation: bool = False, ablation_stats: list | None = None,
             scenarios: list[str] | None = None) -> dict:
    """Split every corpus with the seed, build fresh filters and run all scenarios.

    Returns {scenario: results_table rows}, each row tagged with the seed.
    With artifact_ablation the ablation filters replace the usual ones; the random control is built from each
    scenario's training emails, and its stats (plus seed and scenario) are appended to ablation_stats if given.
    scenarios, if given, restricts the run to those scenario names (default: all of SCENARIOS).
    """
    splits = {name: split_emails(emails, seed=seed) for name, emails in corpora.items()}
    all_filters = build_filters(all_variants)
    rows_by_scenario = {}
    for (scenario, train_corpora), filters in zip(SCENARIOS, all_filters):
        if scenarios is not None and scenario not in scenarios:
            continue
        train_emails = [e for c in train_corpora for e in splits[c][0]]
        if artifact_ablation:
            control_words, stats = frequency_matched_control(train_emails, seed, scenario)
            filters = ablation_filters(control_words)
            if ablation_stats is not None:
                ablation_stats.append({"seed": seed, "scenario": scenario, **stats})
        test_sets = {TEST_SET_NAMES[c]: splits[c][1] if c in train_corpora else corpora[c] for c in corpora}
        print(f"---Seed {seed}, {scenario}: training on {len(train_emails)} emails, testing on "
              + ", ".join(f"{len(emails)} {name}" for name, emails in test_sets.items()) + ".---")
        results = run_experiments(filters, train_emails, test_sets, scenario, save_vocab)
        rows_by_scenario[scenario] = [{"seed": seed, **row} for row in results_table(results)]
    return rows_by_scenario

def run_all_seeds(corpora: dict, seeds: list[int] = SEEDS, raw_dir: Path = EXPERIMENT_RESULTS_DIR, summary_dir: Path = SUMMARY_DIR,
                  all_variants: bool = False, artifact_ablation: bool = False, scenarios: list[str] | None = None):
    """Run every scenario for every seed, then write results_<scenario>.csv (all seeds' rows)
    and summary_<scenario>.csv (mean and std over seeds). The vocabulary is saved for the first seed only.
    With artifact_ablation, also write ablation_stats.csv (one row per seed and scenario) in raw_dir.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    all_rows = {scenario: [] for scenario, _ in SCENARIOS if scenarios is None or scenario in scenarios}
    ablation_stats = []
    for n, seed in enumerate(seeds):
        for scenario, rows in run_seed(corpora, seed, save_vocab=(n == 0), all_variants=all_variants,
                                        artifact_ablation=artifact_ablation, ablation_stats=ablation_stats,
                                        scenarios=scenarios).items():
            all_rows[scenario] += rows
    if artifact_ablation:
        pd.DataFrame(ablation_stats).to_csv(raw_dir / "ablation_stats.csv", index=False)
    for scenario, rows in all_rows.items():
        pd.DataFrame(rows).to_csv(raw_dir / f"results_{scenario}.csv", index=False)
        pd.DataFrame(summarize_seeds(rows)).to_csv(summary_dir / f"summary_{scenario}.csv", index=False)
        print(f"---Results for {scenario} training scenario saved to {raw_dir / f'results_{scenario}.csv'} and {summary_dir / f'summary_{scenario}.csv'}---")

def main():
    """Load the emails once (body text only), then run every scenario for every seed."""
    parser = argparse.ArgumentParser(description="Run the spam filter experiments.")
    parser.add_argument("--all-variants", action="store_true",
                        help="also run the word-score and Naive Bayes preprocessing variants "
                             "(no_stopwords, no_filler_words, no_rare_words, *_cleaned)")
    parser.add_argument("--artifact-ablation", action="store_true",
                        help="run the artifact ablation (baseline, no_artifacts, random_control) on single-corpus "
                             "training (ABLATION_SCENARIOS) over ABLATION_SEEDS and write to "
                             "docs/experiment_results/artifact_ablation/")
    args = parser.parse_args()
    corpora = {
        "enron": load_emails_from_enron(with_subject=False),
        "spamassassin": load_emails_from_spamassasin_dataset(),
        "ling": load_emails_from_ling_spam(with_subject=False),
    }
    if args.artifact_ablation:
        run_all_seeds(corpora, seeds=ABLATION_SEEDS, raw_dir=ABLATION_RESULTS_DIR, summary_dir=ABLATION_SUMMARY_DIR,
                      artifact_ablation=True, scenarios=ABLATION_SCENARIOS)
    else:
        run_all_seeds(corpora, all_variants=args.all_variants)

if __name__ == "__main__":
    main()
