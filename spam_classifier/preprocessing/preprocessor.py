import re
from spam_classifier.dataset.email_message import Email

class Preprocessor:
    """Turns an email into the list of words a filter sees."""

    TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)*")

    def __init__(self, removed_words: list[str], min_length: int = 2):
        """removed_words: words to drop, such as STOPWORDS. Pass [] to keep every word."""
        self.removed_words = set(removed_words)
        self.min_length = min_length


    def tokenize(self, email: Email) -> list[str]:
        """Return lowercase tokens, excluding removed words & single character. Numbers are replaced by <num> token
        """
        return self.tokenize_text(email.get_text())

    def tokenize_text(self, text: str) -> list[str]:
        """tokenize on a raw string."""
        text = text.lower()
        words = re.findall(self.TOKEN_RE, text)
        result = []
        for word in words:
            if word.isdigit():
                result.append("<num>")
            elif word not in self.removed_words and len(word) >= self.min_length:
                result.append(word)
        return result

