"""Frozen verbatim copy of spam_classifier/preprocessing/artifact_preprocessor.py at 4cfa9d2 (before the speed work).
Used only by test_artifact_speed.py as the equivalence reference; do not edit."""
import html
import re
from html.parser import HTMLParser
from spam_classifier.dataset.email_message import Email
from spam_classifier.preprocessing.preprocessor import Preprocessor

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

STEPS = ["html", "footer", "header", "url_email", "artifact_token"]
MIN_HASH_LENGTH = 10
VOWELS = set("aeiouy")


class _TextExtractor(HTMLParser):
    """Collects the visible text; tags become a space, comments and style/script contents are dropped."""

    def __init__(self, spans=None):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self._skip = 0
        self.spans = spans

    def _record(self, removed):
        if self.spans is not None and removed.strip():
            self.spans.append(("html", removed))

    def handle_starttag(self, tag, attrs):
        if tag in ("style", "script"):
            self._skip += 1
        self._record(self.get_starttag_text() or "")
        self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in ("style", "script") and self._skip:
            self._skip -= 1
        self._record(f"</{tag}>")
        self.parts.append(" ")

    def handle_startendtag(self, tag, attrs):
        self._record(self.get_starttag_text() or "")
        self.parts.append(" ")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)
        else:
            self._record(data)

    def handle_comment(self, data):
        self._record(f"<!--{data}-->")

    def handle_decl(self, decl):
        self._record(f"<!{decl}>")

    def handle_pi(self, data):
        self._record(f"<?{data}>")


ENTITY_RE = re.compile(r"&#?\w+;")


def _record_entities(text: str, spans: list) -> None:
    """Record each entity outside tags that unescape() decodes (e.g. &nbsp;) as an html span."""
    for m in ENTITY_RE.finditer(re.sub(r"<[^>]*>", "", text)):
        if html.unescape(m.group(0)) != m.group(0):
            spans.append(("html", m.group(0)))


def strip_html(text: str, spans: list | None = None) -> str:
    """Remove tags, attributes, comments, style/script contents and entities, keeping visible text.

    Text without a '<' only gets entities decoded, so plain text passes through unchanged.
    If spans is a list, a ("html", removed_text) record is appended per removed tag, comment, style/script
    block and entity.
    """
    if spans is not None:
        _record_entities(text, spans)
    if "<" not in text:
        return html.unescape(text)
    parser = _TextExtractor(spans)
    try:
        parser.feed(text)
        parser.close()
    except Exception:
        return html.unescape(text)
    return "".join(parser.parts)


def _sub(regex, text: str, step: str, spans: list | None) -> str:
    """regex.sub(" ", text), recording each removed match as (step, match) when spans is a list."""
    def repl(m):
        spans.append((step, m.group(0)))
        return " "
    return regex.sub(repl if spans is not None else " ", text)


def strip_footers(text: str, spans: list | None = None) -> str:
    """Remove mailing-list footer boilerplate (see FOOTER_PATTERNS), keeping the rest of the text."""
    return _sub(FOOTER_RE, text, "footer", spans)


# Forwarded/quoted mail headers, written from generic knowledge of Outlook, Lotus Notes and RFC-822 formats only.
_FIELD_LABELS = r"from|sent|to|cc|bcc|date|reply\s*-\s*to|message\s*-\s*id"
_NEXT_LABEL = rf"\s(?:{_FIELD_LABELS}|subject)\s*:"
# label, colon (spaced forms allowed) and its value: up to the next field label, end of line or 200 chars
_FIELD = rf"(?:{_FIELD_LABELS})\s*:(?:(?!{_NEXT_LABEL})[^\n]){{0,200}}"
_NAME = r"[a-z][\w.'-]*"
HEADER_SEPARATOR_RE = re.compile(
    r"-{3,}[ \t]*(?:original message|forwarded message)[ \t]*-{3,}"
    r"|-{3,}[ \t]*forwarded by[^\n]{0,200}?(?:-{3,}|$)"
    r"|\bbegin forwarded message:?", re.IGNORECASE | re.MULTILINE)
# fields at line start (after optional quote markers), then further fields chained on the same line;
# Message-ID and Reply-To are distinctive enough to match anywhere
HEADER_FIELDS_RE = re.compile(
    rf"(?:^[ \t]*(?:>[ \t]*)*|\b(?=(?:reply\s*-\s*to|message\s*-\s*id)\s*:)){_FIELD}(?:[ \t]+{_FIELD})*",
    re.IGNORECASE | re.MULTILINE)
# only the label and reply/forward prefixes go; the subject text is content
HEADER_SUBJECT_RE = re.compile(
    r"(?:^[ \t]*(?:>[ \t]*)*subject[ \t]*:|\bsubject[ \t]+:)[ \t]*(?:(?:re|fw|fwd)[ \t]*:[ \t]*)*",
    re.IGNORECASE | re.MULTILINE)
# Lotus Notes hierarchical address: "Name Name/OU/Org@Org", also the spaced "name / hou / ect @ ect"
LOTUS_ADDRESS_RE = re.compile(
    rf"\b{_NAME}(?:[ \t]+{_NAME})?[ \t]*/[ \t]*\w+(?:[ \t]*/[ \t]*\w+)*[ \t]*@[ \t]*\w+(?:\.\w+)*",
    re.IGNORECASE)


def strip_forwarded_headers(text: str, spans: list | None = None) -> str:
    """Remove forwarded/quoted mail header lines: separators, header fields with their values, the
    "Subject:" label with its re:/fw: prefixes (the subject text stays) and Lotus Notes addresses."""
    for regex in (HEADER_SEPARATOR_RE, HEADER_FIELDS_RE, HEADER_SUBJECT_RE, LOTUS_ADDRESS_RE):
        text = _sub(regex, text, "header", spans)
    return text


def strip_urls_emails(text: str, spans: list | None = None) -> str:
    """Drop whole URL and email spans, including the space-separated Ling-Spam forms."""
    return _sub(EMAIL_RE, _sub(URL_RE, text, "url_email", spans), "url_email", spans)


def is_artifact_token(token: str) -> bool:
    """True for mixed letter+digit tokens (xyz123, mp3) and hash-like tokens (>= 10 chars, no vowels). <num> is not one."""
    if token == "<num>":
        return False
    if any(c.isalpha() for c in token) and any(c.isdigit() for c in token):
        return True
    return len(token) >= MIN_HASH_LENGTH and not VOWELS & set(token)


class ArtifactPreprocessor(Preprocessor):
    """Preprocessor that cleans raw text of HTML, list footers, forwarded headers and URL/email spans,
    then drops artifact tokens."""

    def clean(self, text: str, spans: list | None = None) -> str:
        return strip_urls_emails(strip_forwarded_headers(strip_footers(strip_html(text, spans), spans), spans), spans)

    def clean_and_tokenize(self, text: str, spans: list | None = None) -> tuple[str, list[str]]:
        """Return (cleaned text, tokens without artifact tokens); with a spans list, every removal is appended."""
        cleaned = self.clean(text, spans)
        tokens = []
        for token in super().tokenize_text(cleaned):
            if not is_artifact_token(token):
                tokens.append(token)
            elif spans is not None:
                spans.append(("artifact_token", token))
        return cleaned, tokens

    def tokenize_text(self, text: str) -> list[str]:
        return self.clean_and_tokenize(text)[1]


def clean_with_spans(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (cleaned text, [(step, removed_text)]) with step in STEPS, using keep-all tokenization.

    The cleaned text is the output of the four text-level steps; artifact tokens are dropped later, by token.
    """
    spans = []
    cleaned, _ = ArtifactPreprocessor([]).clean_and_tokenize(text, spans)
    return cleaned, spans
