import pandas as pd
import numpy as np

VOCAB_FILE_PATH = "docs/no_stopwords_vocab.csv"
FILLER_FILE_PATH = "docs/filler_list.csv"

def anaylze_filler_words(vocab_csv: str, count_threshold: int = 2000, score_bandwidth: float = 0.05):
    vocab = pd.read_csv(vocab_csv)
    avg_score = np.sum(vocab["score"] * vocab["count"])/np.sum(vocab["count"])
    fillers = vocab[(vocab["count"] >= count_threshold) & (np.abs(vocab["score"]-avg_score) <= score_bandwidth)]
    fillers.to_csv(FILLER_FILE_PATH, index=False)
    pass


if __name__ == "__main__":
    anaylze_filler_words(VOCAB_FILE_PATH)