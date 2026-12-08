"""Derive one filler-word list per training scenario.

Run with: uv run python -m spam_classifier.run_analysis
(after run_experiments has saved each scenario's no_stopwords vocabulary)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .preprocessing.word_lists import FILLER_PATHS

# A filler word must occur at least this often per million training tokens.
# 565 per million is 2000 occurrences on the Enron training set (~3.5M tokens),
# the fixed threshold the first filler list was built with.
COUNT_PER_MILLION = 565
SCORE_BANDWIDTH = 0.05


def vocab_path(scenario: str) -> Path:
    """Where run_experiments saves a scenario's no_stopwords vocabulary."""
    return Path(f"docs/{scenario}_no_stopwords_vocab.csv")


def analyze_filler_words(vocab_csv: Path, filler_csv: Path, count_per_million: float = COUNT_PER_MILLION,
                         score_bandwidth: float = SCORE_BANDWIDTH) -> tuple[int, int]:
    """Write the words that are frequent and score close to the average to filler_csv.

    The count threshold scales with the training set's total token count, so small
    and large training sets get a comparable list. Returns (threshold, words kept).
    """
    vocab = pd.read_csv(vocab_csv)
    total_tokens = vocab["count"].sum()
    count_threshold = round(count_per_million * total_tokens / 1_000_000)
    avg_score = np.sum(vocab["score"] * vocab["count"]) / total_tokens
    fillers = vocab[(vocab["count"] >= count_threshold) & (np.abs(vocab["score"] - avg_score) <= score_bandwidth)]
    fillers.to_csv(filler_csv, index=False)
    return count_threshold, len(fillers)


def main():
    for scenario, filler_csv in FILLER_PATHS.items():
        vocab_csv = vocab_path(scenario)
        if not vocab_csv.exists():
            print(f"{scenario}: skipped, {vocab_csv} not found (run run_experiments first)")
            continue
        threshold, kept = analyze_filler_words(vocab_csv, filler_csv)
        print(f"{scenario}: count >= {threshold}, {kept} filler words -> {filler_csv}")


if __name__ == "__main__":
    main()
