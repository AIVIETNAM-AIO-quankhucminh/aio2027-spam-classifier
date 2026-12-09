import html
import re
from html.parser import HTMLParser
from spam_classifier.dataset.email_message import Email
from .preprocessor import Preprocessor

# Mailing-list footer boilerplate, written from generic knowledge of list software only.
# Each pattern removes just the footer phrase (bounded, never a whole line or email).
FOOTER_PATTERNS = [
    # Mailman: "_____ <list> mailing list", optional list address, "http://.../mailman/listinfo/<list>"
    r"_{3,}\s*[^\n_]{0,80}?\bmailing list\b\s*(?:\S+@\S+\s*)?",
    r"\S*/mailman/(?:listinfo|options|private)\S*",
    # generic list-info footer links/lines
    r"\S*\blist-?info\b\S*",
    # Yahoo! Groups
    r"to (?:un)?subscribe from this group,? send an? e-?mail to:?\s*\S+",
    r"\S+-unsubscribe@\S+",
    r"yahoo!? groups (?:sponsor|links)",
    r"your use of yahoo!? groups is subject to the[^\n]{0,60}?terms of service",
    # Listserv / Majordomo: "To unsubscribe, send mail to <addr> with 'unsubscribe' in the body"
    r"to unsubscribe,?[^\n]{0,120}?\bin the (?:body|message|text)\b(?: of (?:the|your) (?:message|e-?mail))?",
    r"(?:send|e-?mail|mail)[^\n]{0,80}?\b(?:unsubscribe|signoff)\b[^\n]{0,40}?\bin the (?:body|message)\b",
    r"\b(?:unsubscribe|signoff)\b[^\n]{0,40}?(?:listserv|majordomo)@\S+",
]
FOOTER_RE = re.compile("|".join(f"(?:{p})" for p in FOOTER_PATTERNS), re.IGNORECASE)

# URL and email spans, in normal and in the space-separated form of the pre-tokenized Ling-Spam corpus
# ("http : / / www . x . org / a", "jdoe @ univ . edu"). A spaced separator needs a space on both sides
# and a spaced "." must be followed by a lowercase letter or digit, so "end . The" is not eaten.
_SEG = r"[\w~%+\-=?&#]+"
_SEP = r"(?:/|\s+/\s+|\.(?=[a-z0-9])|\s+\.\s+(?=[a-z0-9])|:(?=\d))"
URL_RE = re.compile(
    r"(?:(?i:(?:https?|ftp)\s*:\s*/\s*/|www\s*\.)\s*" + _SEG + "(?:" + _SEP + _SEG + ")*)"
    r"|(?i:\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}/\S*)")
EMAIL_RE = re.compile(r"[\w+-]+(?:\s*\.\s*[\w+-]+)*\s*@\s*[\w-]+(?:\s*\.\s*[a-z0-9-]+)+")

MIN_HASH_LENGTH = 10
VOWELS = set("aeiouy")


class _TextExtractor(HTMLParser):
    """Collects the visible text; tags become a space, comments and style/script contents are dropped."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("style", "script"):
            self._skip += 1
        self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in ("style", "script") and self._skip:
            self._skip -= 1
        self.parts.append(" ")

    def handle_startendtag(self, tag, attrs):
        self.parts.append(" ")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def strip_html(text: str) -> str:
    """Remove tags, attributes, comments, style/script contents and entities, keeping visible text.

    Text without a '<' only gets entities decoded, so plain text passes through unchanged.
    """
    if "<" not in text:
        return html.unescape(text)
    parser = _TextExtractor()
    try:
        parser.feed(text)
        parser.close()
    except Exception:
        return html.unescape(text)
    return "".join(parser.parts)


def strip_footers(text: str) -> str:
    """Remove mailing-list footer boilerplate (see FOOTER_PATTERNS), keeping the rest of the text."""
    return FOOTER_RE.sub(" ", text)


def strip_urls_emails(text: str) -> str:
    """Drop whole URL and email spans, including the space-separated Ling-Spam forms."""
    return EMAIL_RE.sub(" ", URL_RE.sub(" ", text))


def is_artifact_token(token: str) -> bool:
    """True for mixed letter+digit tokens (xyz123, mp3) and hash-like tokens (>= 10 chars, no vowels). <num> is not one."""
    if token == "<num>":
        return False
    if any(c.isalpha() for c in token) and any(c.isdigit() for c in token):
        return True
    return len(token) >= MIN_HASH_LENGTH and not VOWELS & set(token)


class ArtifactPreprocessor(Preprocessor):
    """Preprocessor that cleans raw text of HTML, list footers and URL/email spans, then drops artifact tokens."""

    def clean(self, text: str) -> str:
        return strip_urls_emails(strip_footers(strip_html(text)))

    def tokenize_text(self, text: str) -> list[str]:
        return [t for t in super().tokenize_text(self.clean(text)) if not is_artifact_token(t)]
