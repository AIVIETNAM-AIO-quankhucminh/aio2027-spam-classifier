from .filters import WordScoreFilter, AlwaysNotSpamFilter, NaiveBayesFilter
from .preprocessing import (Preprocessor, STOPWORDS, FILLER_WORDS_ENRON, FILLER_WORDS_SPAMASSASSIN, FILLER_WORDS_ENRON_SPAMASSASSIN,
                            FILLER_WORDS_ENRON_LING, FILLER_WORDS_LING, FILLER_WORDS_SPAMASSASSIN_LING)
from .run_analysis import vocab_path
from .dataset import Email,load_emails_from_enron, split_emails, load_emails_from_spamassasin_dataset, load_emails_from_ling_spam
from .evaluation import Evaluator, results_table
from pathlib import Path
from tqdm import tqdm
import pandas as pd

EXPERIMENT_RESULTS_DIR = Path("docs/experiment_results/raw")

"""Run with: uv run python -m spam_classifier.run_experiments"""

def filters_with_filler_list(filler_words: list[str]) -> dict:
    """Return {name: detector} for the results table, changing one thing at a time:

    always_not_spam, word_scores, no_stopwords, no_filler_words,
    no_rare_words, word_scores_cleaned, naive_bayes_keep_all, naive_bayes_cleaned.

    filler_words is the training scenario's filler list; no_filler_words,
    word_scores_cleaned and naive_bayes_cleaned remove it.
    """
    keep_all = Preprocessor([])
    no_stopwords = Preprocessor(STOPWORDS)
    no_filler_words = Preprocessor(filler_words)
    cleaned = Preprocessor(STOPWORDS + filler_words)
    return {
        "always_not_spam": AlwaysNotSpamFilter(),
        "word_scores": WordScoreFilter(keep_all, 0),
        "no_stopwords": WordScoreFilter(no_stopwords, 0),
        "no_filler_words": WordScoreFilter(no_filler_words, 0),
        "no_rare_words": WordScoreFilter(keep_all, 2),
        "word_scores_cleaned": WordScoreFilter(cleaned, 2),
        "naive_bayes_keep_all": NaiveBayesFilter(keep_all, 0),
        "naive_bayes_cleaned": NaiveBayesFilter(cleaned, 2)
    }

def build_filters() -> tuple[dict, dict, dict, dict, dict, dict]:
    """Return one filter dict per training scenario, each using that scenario's filler list:
    Enron, SpamAssassin, Enron + SpamAssassin, Enron + Ling Spam, Ling Spam, SpamAssassin + Ling Spam.
    """
    return (
        filters_with_filler_list(FILLER_WORDS_ENRON),
        filters_with_filler_list(FILLER_WORDS_SPAMASSASSIN),
        filters_with_filler_list(FILLER_WORDS_ENRON_SPAMASSASSIN),
        filters_with_filler_list(FILLER_WORDS_ENRON_LING),
        filters_with_filler_list(FILLER_WORDS_LING),
        filters_with_filler_list(FILLER_WORDS_SPAMASSASSIN_LING),
    )

def avg_tokens(emails: list, preprocessor) -> float:
    return sum(len(preprocessor.tokenize(e)) for e in emails) / len(emails) if emails else 0.0

def run_experiments(filters: dict, train_emails: list, test_sets: dict, scenario: str) -> dict:
    """Fit every detector on train_emails and return {name: metrics dict} on test_emails.

    The no_stopwords vocabulary is saved per scenario; run_analysis derives the
    scenario's filler list from it.
    """
    evaluators = {name: Evaluator(test_emails) for name, test_emails in test_sets.items()}
    results = {}
    progress = tqdm(filters.items(), desc="Experiments", unit="filter")
    for name, filter in progress:
        progress.set_postfix_str(name)
        filter.fit(train_emails)
        vocab = filter.get_vocabulary() if isinstance(filter, WordScoreFilter) else {}
        if name == "no_stopwords":
            df = pd.DataFrame.from_dict(vocab, orient="index")
            df.index.name = "word"
            df.to_csv(vocab_path(scenario), index=True)

        for test_name, evaluator in evaluators.items():
            metrics = evaluator.evaluate(filter)
            if name not in results:
                results[name] = {}
            results[name][test_name] = metrics
            results[name][test_name].update({
                "vocabulary_size": len(vocab),
                "top_spam_words": [entry[0] for entry in list(vocab.items())[:10]],
                "avg_tokens": avg_tokens(test_sets[test_name], filter.preprocessor) if hasattr(filter, 'preprocessor') else 0.0
            })
    return results

def _persist_results_to_csv(results: dict, filename: str):
    # convert results to table and persist to CSV
    rows = results_table(results)
    df = pd.DataFrame(rows)
    df.to_csv(filename, index=False)

def main():
    """Load the emails, split them, run the experiments and print the results table."""

    enron_ds = load_emails_from_enron()
    spamassassin_ds = load_emails_from_spamassasin_dataset()
    train_emails_enron, test_emails_enron = split_emails(enron_ds)
    train_emails_spamassassin, test_emails_spamassassin = split_emails(spamassassin_ds)
    ling_spam_ds = load_emails_from_ling_spam()
    train_emails_ling, test_emails_ling = split_emails(ling_spam_ds)

    filters_enron, filters_spamassassin, filters_enron_spamassassin, filters_enron_ling, filters_ling, filters_spamassassin_ling = build_filters()

    print(f"---Training on {len(train_emails_enron)} Enron emails, testing on {len(test_emails_enron)} Enron emails, {len(spamassassin_ds)} SpamAssassin emails and {len(ling_spam_ds)} Ling Spam emails.---")
    results_1 = run_experiments(filters_enron, train_emails_enron, {"enron_test": test_emails_enron, "spamassassin_test": spamassassin_ds, "ling_spam_test": ling_spam_ds}, "enron")
    _persist_results_to_csv(results_1, EXPERIMENT_RESULTS_DIR / "results_enron.csv")
    print(f"---Results for Enron training scenario saved to {EXPERIMENT_RESULTS_DIR / 'results_enron.csv'}---")

    print(f"---Training on {len(train_emails_spamassassin)} SpamAssassin emails, testing on {len(test_emails_spamassassin)} SpamAssassin emails, {len(enron_ds)} Enron emails and {len(ling_spam_ds)} Ling Spam emails.---")
    results_2 = run_experiments(filters_spamassassin, train_emails_spamassassin, {"enron_test": enron_ds, "spamassassin_test": test_emails_spamassassin, "ling_spam_test": ling_spam_ds}, "spamassassin")
    _persist_results_to_csv(results_2, EXPERIMENT_RESULTS_DIR / "results_spamassassin.csv")
    print(f"---Results for SpamAssassin training scenario saved to {EXPERIMENT_RESULTS_DIR / 'results_spamassassin.csv'}---")

    print(f"---Training on {len(train_emails_spamassassin + train_emails_enron)} Enron + SpamAssassin emails, testing on {len(test_emails_spamassassin)} SpamAssassin emails, {len(test_emails_enron)} Enron emails and {len(ling_spam_ds)} Ling Spam emails.---")
    results_3 = run_experiments(filters_enron_spamassassin, train_emails_spamassassin + train_emails_enron, {"enron_test": test_emails_enron, "spamassassin_test": test_emails_spamassassin, "ling_spam_test": ling_spam_ds}, "enron_spamassassin")
    _persist_results_to_csv(results_3, EXPERIMENT_RESULTS_DIR / "results_enron_spamassassin.csv")
    print(f"---Results for Enron + SpamAssassin training scenario saved to {EXPERIMENT_RESULTS_DIR / 'results_enron_spamassassin.csv'}---")

    train_emails_enron_ling = train_emails_enron + train_emails_ling
    print(f"---Training on {len(train_emails_enron_ling)} Enron + Ling Spam emails, testing on {len(test_emails_enron)} Enron emails, {len(spamassassin_ds)} SpamAssassin emails and {len(test_emails_ling)} Ling Spam emails.---")
    results_4 = run_experiments(filters_enron_ling, train_emails_enron_ling, {"enron_test": test_emails_enron, "spamassassin_test": spamassassin_ds, "ling_spam_test": test_emails_ling}, "enron_ling")
    _persist_results_to_csv(results_4, EXPERIMENT_RESULTS_DIR / "results_enron_ling.csv")
    print(f"---Results for Enron + Ling Spam training scenario saved to {EXPERIMENT_RESULTS_DIR / 'results_enron_ling.csv'}---")

    print(f"---Training on {len(train_emails_ling)} Ling Spam emails, testing on {len(enron_ds)} Enron emails, {len(spamassassin_ds)} SpamAssassin emails and {len(test_emails_ling)} Ling Spam emails.---")
    results_5 = run_experiments(filters_ling, train_emails_ling, {"enron_test": enron_ds, "spamassassin_test": spamassassin_ds, "ling_spam_test": test_emails_ling}, "ling")
    _persist_results_to_csv(results_5, EXPERIMENT_RESULTS_DIR / "results_ling.csv")
    print(f"---Results for Ling Spam training scenario saved to {EXPERIMENT_RESULTS_DIR / 'results_ling.csv'}---")

    train_emails_spamassassin_ling = train_emails_spamassassin + train_emails_ling
    print(f"---Training on {len(train_emails_spamassassin_ling)} SpamAssassin + Ling Spam emails, testing on {len(enron_ds)} Enron emails, {len(test_emails_spamassassin)} SpamAssassin emails and {len(test_emails_ling)} Ling Spam emails.---")
    results_6 = run_experiments(filters_spamassassin_ling, train_emails_spamassassin_ling, {"enron_test": enron_ds, "spamassassin_test": test_emails_spamassassin, "ling_spam_test": test_emails_ling}, "spamassassin_ling")
    _persist_results_to_csv(results_6, EXPERIMENT_RESULTS_DIR / "results_spamassassin_ling.csv")
    print(f"---Results for SpamAssassin + Ling Spam training scenario saved to {EXPERIMENT_RESULTS_DIR / 'results_spamassassin_ling.csv'}---")

if __name__ == "__main__": 
    main()
