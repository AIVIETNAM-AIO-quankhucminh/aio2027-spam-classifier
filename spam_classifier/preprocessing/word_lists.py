import nltk
from nltk.corpus import stopwords
import pandas as pd
from pathlib import Path

FILLER_LIST_PATH = Path("docs/filler_list.csv")

def _load_english_stopwords() -> list[str]:
    """Return NLTK's English stopwords, downloading the corpus on first use."""
    try:
        words = stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = stopwords.words("english")
    return list(dict.fromkeys(words))

def _load_filler_list() -> list[str]:
    filler = []
    if FILLER_LIST_PATH.exists():
        df = pd.read_csv(FILLER_LIST_PATH)
        filler = df["word"].to_list()
    return filler
        



STOPWORDS = _load_english_stopwords()
FILLER_WORDS = _load_filler_list()  # Found by looking at the most common words in the training emails.
