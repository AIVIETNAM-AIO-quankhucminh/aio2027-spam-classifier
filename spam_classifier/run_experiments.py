from .filters import WordScoreFilter, AlwaysNotSpamFilter, NaiveBayesFilter
from .preprocessing import Preprocessor, STOPWORDS, FILLER_WORDS_ENRON, FILLER_WORDS_SPAMASSASSIN, FILLER_WORDS_COMBINED
from .dataset import Email,load_emails_from_enron, split_emails, load_emails_from_spamassasin_dataset, load_emails_from_ling_spam
from .evaluation import Evaluator
from pathlib import Path
from tqdm import tqdm
import pandas as pd

"""Run with: uv run python -m spam_classifier.run_experiments"""

def build_filters() -> dict:
    """Return {name: detector} for the results table, changing one thing at a time:

    always_not_spam, word_scores, no_stopwords, no_filler_words,
    no_rare_words, word_scores_cleaned, naive_bayes_cleaned.
    """
    preprocessor_keep_all = Preprocessor([])
    preprocessor_no_stopwords = Preprocessor(STOPWORDS)
    preprocessor_no_filler_words_enron = Preprocessor(FILLER_WORDS_ENRON)
    preprocessor_no_filler_words_spamassassin = Preprocessor(FILLER_WORDS_SPAMASSASSIN)
    preprocessor_no_filler_words_combined = Preprocessor(FILLER_WORDS_COMBINED)
    preprocessor_cleaned_enron = Preprocessor(STOPWORDS + FILLER_WORDS_ENRON)
    preprocessor_cleaned_spamassassin = Preprocessor(STOPWORDS + FILLER_WORDS_SPAMASSASSIN)
    preprocessor_cleaned_combined = Preprocessor(STOPWORDS + FILLER_WORDS_COMBINED)

    always_not_spam = AlwaysNotSpamFilter()
    word_scores_keep_all = WordScoreFilter(preprocessor_keep_all,0)
    word_scores_no_stopwords = WordScoreFilter(preprocessor_no_stopwords,0)
    word_scores_no_filler_words_enron = WordScoreFilter(preprocessor_no_filler_words_enron,0)
    word_scores_no_filler_words_spamassassin = WordScoreFilter(preprocessor_no_filler_words_spamassassin,0)
    word_scores_no_filler_words_combined = WordScoreFilter(preprocessor_no_filler_words_combined,0)
    word_scores_no_rare_words = WordScoreFilter(preprocessor_keep_all, 2)
    word_scores_cleaned_enron = WordScoreFilter(preprocessor_cleaned_enron, 2)
    word_scores_cleaned_spamassassin = WordScoreFilter(preprocessor_cleaned_spamassassin, 2)
    word_scores_cleaned_combined = WordScoreFilter(preprocessor_cleaned_combined, 2)
    naive_bayes__keep_all = NaiveBayesFilter(preprocessor_keep_all, 0)
    naive_bayes_cleaned_enron = NaiveBayesFilter(preprocessor_cleaned_enron, 2)
    naive_bayes_cleaned_spamassassin = NaiveBayesFilter(preprocessor_cleaned_spamassassin, 2)
    naive_bayes_cleaned_combined = NaiveBayesFilter(preprocessor_cleaned_combined, 2)

    filters_enron = {
        "always_not_spam": always_not_spam,
        "word_scores": word_scores_keep_all,
        "no_stopwords": word_scores_no_stopwords,
        "no_filler_words": word_scores_no_filler_words_enron,
        "no_rare_words": word_scores_no_rare_words,
        "word_scores_cleaned": word_scores_cleaned_enron,
        "naive_bayes_keep_all": naive_bayes__keep_all,
        "naive_bayes_cleaned": naive_bayes_cleaned_enron
    }

    filters_spamassassin = {
        "always_not_spam": always_not_spam,
        "word_scores": word_scores_keep_all,
        "no_stopwords": word_scores_no_stopwords,
        "no_filler_words": word_scores_no_filler_words_spamassassin,
        "no_rare_words": word_scores_no_rare_words,
        "word_scores_cleaned": word_scores_cleaned_spamassassin,
        "naive_bayes_keep_all": naive_bayes__keep_all,
        "naive_bayes_cleaned": naive_bayes_cleaned_spamassassin
    }

    filters_combined = {
        "always_not_spam": always_not_spam,
        "word_scores": word_scores_keep_all,
        "no_stopwords": word_scores_no_stopwords,
        "no_filler_words": word_scores_no_filler_words_combined,
        "no_rare_words": word_scores_no_rare_words,
        "word_scores_cleaned": word_scores_cleaned_combined,
        "naive_bayes__keep_all": naive_bayes__keep_all,
        "naive_bayes_cleaned": naive_bayes_cleaned_combined
    }

    return filters_enron, filters_spamassassin, filters_combined

def avg_tokens(emails: list, preprocessor) -> float:
    return sum(len(preprocessor.tokenize(e)) for e in emails) / len(emails) if emails else 0.0

def run_experiments(filters: dict, train_emails: list, test_sets: dict) -> dict:
    """Fit every detector on train_emails and return {name: metrics dict} on test_emails."""
    evaluators = {name: Evaluator(test_emails) for name, test_emails in test_sets.items()}
    results = {}
    progress = tqdm(filters.items(), desc="Experiments", unit="filter")
    for name, filter in progress:
        progress.set_postfix_str(name)
        filter.fit(train_emails)
        vocab = filter.get_vocabulary() if isinstance(filter, WordScoreFilter) else {}
        # save vocab to CSV for analysis
        df = pd.DataFrame.from_dict(vocab,orient="index")
        df.index.name = "word"
        df.to_csv(f"docs/{name}_vocab.csv", index=True)
        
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


def main():
    """Load the emails, split them, run the experiments and print the results table."""

    enron_ds = load_emails_from_enron()
    spamassassin_ds = load_emails_from_spamassasin_dataset()
    train_emails_enron, test_emails_enron = split_emails(enron_ds)
    train_emails_spamassassin, test_emails_spamassassin = split_emails(spamassassin_ds)
    ling_spam_ds = load_emails_from_ling_spam()

    filters_enron, filters_spamassassin, filters_combined = build_filters()

    print(f"---Training on {len(train_emails_enron)} Enron emails, testing on {len(test_emails_enron)} Enron emails and {len(spamassassin_ds)} SpamAssassin emails.---")
    results_1 = run_experiments(filters_enron, train_emails_enron, {"enron_test": test_emails_enron, "spamassassin_test": spamassassin_ds})
    for name, metrics in results_1.items():
        print(f"{name}: {metrics}")

    print(f"---Training on {len(train_emails_spamassassin)} SpamAssassin emails, testing on {len(test_emails_spamassassin)} SpamAssassin emails and {len(enron_ds)} Enron emails.---")
    results_2 = run_experiments(filters_spamassassin, train_emails_spamassassin, {"enron_test": enron_ds, "spamassassin_test": test_emails_spamassassin})
    for name, metrics in results_2.items():
        print(f"{name}: {metrics}")

    print(f"---Training on {len(train_emails_spamassassin + train_emails_enron)} from both datasets, testing on {len(test_emails_spamassassin)} SpamAssassin emails, {len(test_emails_enron)} Enron emails and {len(ling_spam_ds)} Ling Spam emails.---")
    results_3 = run_experiments(filters_combined, train_emails_spamassassin + train_emails_enron, {"enron_test": test_emails_enron, "spamassassin_test": test_emails_spamassassin, "ling_spam_test": ling_spam_ds})
    for name, metrics in results_3.items():
        print(f"{name}: {metrics}")

if __name__ == "__main__": 
    main()
