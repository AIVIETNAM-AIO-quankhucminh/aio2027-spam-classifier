from .filters import WordScoreFilter, AlwaysNotSpamFilter, NaiveBayesFilter
from .preprocessing import Preprocessor, STOPWORDS, FILLER_WORDS
from .dataset import Email,load_emails_from_csv, split_emails, load_emails_from_spamassasin_dataset
from .evaluation import Evaluator
from pathlib import Path
from tqdm import tqdm
import pandas as pd

"""Run with: uv run python -m spam_classifier.run_experiments"""

EMAIL_DATA_PATH = "data/raw"
SPAMASSASSIN_DATASET_NAME = "talby/spamassassin"

def build_filters() -> dict:
    """Return {name: detector} for the results table, changing one thing at a time:

    always_not_spam, word_scores, no_stopwords, no_filler_words,
    no_rare_words, word_scores_cleaned, naive_bayes_cleaned.
    """
    preprocessor_keep_all = Preprocessor([])
    preprocessor_no_stopwords = Preprocessor(STOPWORDS)
    preprocessor_no_filler_words = Preprocessor(FILLER_WORDS)
    preprocessor_cleaned = Preprocessor(STOPWORDS + FILLER_WORDS)

    always_not_spam = AlwaysNotSpamFilter()
    word_scores_keep_all = WordScoreFilter(preprocessor_keep_all,0)
    word_scores_no_stopwords = WordScoreFilter(preprocessor_no_stopwords,0)
    word_scores_no_filler_words = WordScoreFilter(preprocessor_no_filler_words,0)
    word_scores_no_rare_words = WordScoreFilter(preprocessor_keep_all, 2)
    word_scores_cleaned = WordScoreFilter(preprocessor_cleaned, 2)
    naive_bayes_cleaned = NaiveBayesFilter(preprocessor_cleaned, 5)

    return {
        "always_not_spam": always_not_spam,
        "word_scores": word_scores_keep_all,
        "no_stopwords": word_scores_no_stopwords,
        "no_filler_words": word_scores_no_filler_words,
        "no_rare_words": word_scores_no_rare_words,
        "word_scores_cleaned": word_scores_cleaned,
        "naive_bayes_cleaned": naive_bayes_cleaned
    }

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
    # load enron dataset from CSV file
    csv_path = Path(EMAIL_DATA_PATH)
    if not csv_path.exists() or not csv_path.is_dir():
        raise FileNotFoundError(f"EMAIL_DATA_PATH {EMAIL_DATA_PATH} does not exist or is not a directory.")
    csv_files = list(csv_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in EMAIL_DATA_PATH {EMAIL_DATA_PATH}.")
    dataset = str(csv_files[0])

    train_emails, test_emails_enron = split_emails(load_emails_from_csv(dataset))
    filters = build_filters()

    results = run_experiments(filters, train_emails, {"enron_test": test_emails_enron, "spamassassin_test": load_emails_from_spamassasin_dataset(SPAMASSASSIN_DATASET_NAME)})
    for name, metrics in results.items():
        print(f"{name}: {metrics}")
        print()
        print()

if __name__ == "__main__": 
    main()
