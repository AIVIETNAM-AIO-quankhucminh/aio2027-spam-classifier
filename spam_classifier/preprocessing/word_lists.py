import nltk
from nltk.corpus import stopwords
import pandas as pd
from pathlib import Path

ENRON_FILLER = Path("docs/filler_list_enron_train.csv")
SPAMASSASSIN_FILLER = Path("docs/filler_list_spamassasin_train.csv")
COMBINED_FILLER = Path("docs/filler_list_combined_train.csv")

def _load_english_stopwords() -> list[str]:
    """Return NLTK's English stopwords, downloading the corpus on first use."""
    try:
        words = stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = stopwords.words("english")
    return list(dict.fromkeys(words))

def _load_filler_list(filler_path: Path) -> list[str]:
    filler = []
    if filler_path.exists():
        df = pd.read_csv(filler_path)
        filler = df["word"].to_list()
    return filler
        



STOPWORDS = _load_english_stopwords()
FILLER_WORDS_ENRON = _load_filler_list(ENRON_FILLER)  # Found by looking at the most common words in the training emails.
FILLER_WORDS_SPAMASSASSIN = _load_filler_list(SPAMASSASSIN_FILLER)  # Found by looking at the most common words in the training emails.
FILLER_WORDS_COMBINED = _load_filler_list(COMBINED_FILLER)  # Found by looking at the most common words in the training emails.
