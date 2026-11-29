import nltk
from nltk.corpus import stopwords


def _load_english_stopwords() -> list[str]:
    """Return NLTK's English stopwords, downloading the corpus on first use."""
    try:
        words = stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = stopwords.words("english")
    return list(dict.fromkeys(words))


STOPWORDS = _load_english_stopwords()
FILLER_WORDS = []  # Found by looking at the most common words in the training emails.
