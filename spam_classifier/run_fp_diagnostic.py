"""Run with: uv run python -m spam_classifier.run_fp_diagnostic

Finds which tokens drive false positives (ham predicted as spam) in the six single-corpus
cross-corpus tests (train on the seed-1 train split of one corpus, test on the full other corpus),
for the word_scores and naive_bayes_keep_all settings. The ranked tokens are written for hand-labelling
(artifact / spam_signal / topic_generic) in the empty `label` column.
"""
import math
import re
from pathlib import Path
import pandas as pd

from .filters import WordScoreFilter, NaiveBayesFilter
from .preprocessing import Preprocessor
from .dataset import load_emails_from_enron, split_emails, load_emails_from_spamassasin_dataset, load_emails_from_ling_spam
from .evaluation import Evaluator

OUTPUT_DIR = Path("docs/experiment_results/fp_diagnostic")
SEED = 1
TOP_K = 200
CONTEXT_CHARS = 40
MAX_SNIPPETS = 3
SNIPPET_SEPARATOR = " || "
MODELS = {"word_scores": "ws", "naive_bayes_keep_all": "nb"}  # model name -> contribution kind
TOKEN_COLUMNS = ["token", "total_contribution", "mean_contribution", "n_fp_emails_containing",
                 "train_spam_count", "train_ham_count", "frac_in_url_or_email", "context", "label"]

# Simple raw-text patterns. URL: http(s)://..., www...., or a bare domain.tld/path. Email: \S+@\S+\.\w+.
URL_RE = re.compile(r"https?://\S+|www\.\S+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}/\S*", re.IGNORECASE)
EMAIL_RE = re.compile(r"\S+@\S+\.\w+")


def new_filter(kind: str):
    """A fresh filter with the baseline settings: Preprocessor([]) and min_count 0."""
    return (WordScoreFilter if kind == "ws" else NaiveBayesFilter)(Preprocessor([]), 0)


def token_contributions_nb(filter: NaiveBayesFilter, email) -> list:
    """Return [(token, log(P(w|spam)/P(w|ham)))] per occurrence, as in NaiveBayesFilter.log_odds.

    The prior is excluded, so sum(terms) + log(prob_spam / prob_normal) == filter.log_odds(email).
    """
    terms = []
    for word in filter.preprocessor.tokenize(email):
        if word not in filter.spam_counts and word not in filter.normal_counts:
            continue
        p_spam = (filter.spam_counts.get(word, 0) + 1) / (filter.total_spam_words + filter.vocab_size)
        p_normal = (filter.normal_counts.get(word, 0) + 1) / (filter.total_normal_words + filter.vocab_size)
        terms.append((word, math.log(p_spam) - math.log(p_normal)))
    return terms


def token_contributions_ws(filter: WordScoreFilter, email) -> list:
    """Return [(token, (score - threshold) / n_known_words)] for each known word of the email (as a set).

    The values sum to filter.score(email) - filter.threshold, or [] if no word is known.
    """
    scored = filter.calculate_word_score(email)
    return [(word, (score - filter.threshold) / len(scored)) for word, score in scored]


def contributions(filter, email, kind: str) -> list:
    return token_contributions_nb(filter, email) if kind == "nb" else token_contributions_ws(filter, email)


def false_positives(filter, emails: list) -> list:
    """Return (email, predict score) for every true-ham email the filter predicts as spam."""
    result = []
    for email in emails:
        if email.is_spam:
            continue
        predicted, score = filter.predict(email)
        if predicted:
            result.append((email, score))
    return result


def raw_spans(text: str) -> list:
    """(start, end) spans of URLs and email addresses in the raw text."""
    return [m.span() for r in (URL_RE, EMAIL_RE) for m in r.finditer(text)]


def token_pattern(token: str):
    """Regex locating a token in raw text. Approximation: case-insensitive, delimited by non-alphanumerics;
    "<num>" matches any digit run. Tokens are matched literally, so one the tokenizer splits differently
    from the raw text (e.g. around apostrophes) may be missed.
    """
    body = r"\d+" if token == "<num>" else re.escape(token)
    return re.compile(r"(?<![a-z0-9])" + body + r"(?![a-z0-9])", re.IGNORECASE)


def span_stats(token: str, text: str, spans: list = None) -> tuple:
    """Return (occurrences of token in text, occurrences inside a URL or email span)."""
    spans = raw_spans(text) if spans is None else spans
    total = inside = 0
    for m in token_pattern(token).finditer(text):
        total += 1
        inside += any(s <= m.start() and m.end() <= e for s, e in spans)
    return total, inside


def snippet(token: str, text: str, chars: int = CONTEXT_CHARS):
    """Raw text around the first occurrence of token (+-chars), whitespace collapsed; None if not found."""
    m = token_pattern(token).search(text)
    if m is None:
        return None
    return " ".join(text[max(0, m.start() - chars):m.end() + chars].split())


def aggregate_fp_contributions(filter, fp_emails: list, kind: str, top_k: int = TOP_K) -> list:
    """Sum each token's contribution over the false-positive emails; return the top_k by total (spam-pushing first).

    Each row is a dict with TOKEN_COLUMNS plus n_occurrences / n_in_span (raw counts, for pooling).
    kind is "nb" or "ws". Context snippets come from different FP emails (the first MAX_SNIPPETS containing the token).
    """
    totals, containing = {}, {}
    for i, email in enumerate(fp_emails):
        for token, value in contributions(filter, email, kind):
            totals[token] = totals.get(token, 0.0) + value
            emails_with = containing.setdefault(token, [])
            if not emails_with or emails_with[-1] != i:
                emails_with.append(i)
    ranked = sorted(totals, key=lambda t: (-totals[t], t))[:top_k]
    texts = [e.get_text() for e in fp_emails]
    spans = {}
    rows = []
    for token in ranked:
        n_occ = n_in = 0
        snippets = []
        for i in containing[token]:
            if i not in spans:
                spans[i] = raw_spans(texts[i])
            total, inside = span_stats(token, texts[i], spans[i])
            n_occ, n_in = n_occ + total, n_in + inside
            if len(snippets) < MAX_SNIPPETS:
                s = snippet(token, texts[i])
                if s:
                    snippets.append(s)
        n_emails = len(containing[token])
        rows.append({
            "token": token,
            "total_contribution": totals[token],
            "mean_contribution": totals[token] / n_emails,
            "n_fp_emails_containing": n_emails,
            "train_spam_count": filter.spam_counts.get(token, 0),
            "train_ham_count": filter.normal_counts.get(token, 0),
            "frac_in_url_or_email": n_in / n_occ if n_occ else 0.0,
            "context": SNIPPET_SEPARATOR.join(snippets),
            "label": "",
            "n_occurrences": n_occ,
            "n_in_span": n_in,
        })
    return rows


def summarize_fps(filter, fp: list, n_test_ham: int, kind: str) -> dict:
    """One fp_summary row. mean_fp_total is the mean predict score of the FPs: the total log-odds (prior
    included) for NB, the margin score - threshold for word scores. mean_fp_word_term is the mean summed token
    contribution; for word scores it equals the margin, for NB it is mean_fp_total minus the prior.
    """
    n_fp = len(fp)
    return {
        "n_test_ham": n_test_ham,
        "n_fp": n_fp,
        "fpr": n_fp / n_test_ham if n_test_ham else 0.0,
        "prior_log_ratio": math.log(filter.prob_spam / filter.prob_normal) if kind == "nb" else None,
        "mean_fp_total": sum(score for _, score in fp) / n_fp if n_fp else None,
        "mean_fp_word_term": sum(v for e, _ in fp for _, v in contributions(filter, e, kind)) / n_fp if n_fp else None,
    }


def build_to_label(token_rows: dict) -> list:
    """Union of tokens over {"<train>_to_<test>_<model>": rows}, one row per token, most widespread first."""
    merged = {}
    for name, rows in token_rows.items():
        for r in rows:
            m = merged.setdefault(r["token"], {"appears_in": [], "max": r["total_contribution"], "occ": 0, "inside": 0, "context": []})
            m["appears_in"].append(name)
            m["max"] = max(m["max"], r["total_contribution"])
            m["occ"] += r["n_occurrences"]
            m["inside"] += r["n_in_span"]
            for s in filter(None, r["context"].split(SNIPPET_SEPARATOR)):
                if s not in m["context"]:
                    m["context"].append(s)
    out = [{"token": t, "appears_in": ";".join(m["appears_in"]), "max_total_contribution": m["max"],
            "frac_in_url_or_email": m["inside"] / m["occ"] if m["occ"] else 0.0,
            "context": SNIPPET_SEPARATOR.join(m["context"][:MAX_SNIPPETS]), "label": ""} for t, m in merged.items()]
    return sorted(out, key=lambda r: (-len(r["appears_in"].split(";")), -r["max_total_contribution"], r["token"]))


def run_diagnostic(corpora: dict, output_dir: Path = OUTPUT_DIR, seed: int = SEED, top_k: int = TOP_K):
    """Write fp_tokens_*.csv, fp_summary.csv and to_label.csv for every train/test corpus pair and model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = {name: split_emails(emails, seed=seed) for name, emails in corpora.items()}
    token_rows, summary = {}, []
    for train in corpora:
        for model, kind in MODELS.items():
            spam_filter = new_filter(kind)
            spam_filter.fit(splits[train][0])
            for test in corpora:
                if test == train:
                    continue
                emails = corpora[test]
                fps = false_positives(spam_filter, emails)
                evaluator_fp = Evaluator(emails).evaluate(spam_filter)["fp"]
                assert len(fps) == evaluator_fp, f"{train}->{test} {model}: {len(fps)} FPs vs Evaluator {evaluator_fp}"
                name = f"{train}_to_{test}_{model}"
                rows = aggregate_fp_contributions(spam_filter, [e for e, _ in fps], kind, top_k)
                token_rows[name] = rows
                pd.DataFrame(rows, columns=TOKEN_COLUMNS).to_csv(output_dir / f"fp_tokens_{name}.csv", index=False)
                summary.append({"train": train, "test": test, "model": model,
                                **summarize_fps(spam_filter, fps, sum(not e.is_spam for e in emails), kind)})
                print(f"---{name}: {len(fps)} false positives---")
    pd.DataFrame(summary).to_csv(output_dir / "fp_summary.csv", index=False)
    pd.DataFrame(build_to_label(token_rows)).to_csv(output_dir / "to_label.csv", index=False)


def main():
    """Load the emails once (body text only, as run_experiments does), then run the diagnostic."""
    corpora = {
        "enron": load_emails_from_enron(with_subject=False),
        "spamassassin": load_emails_from_spamassasin_dataset(),
        "ling": load_emails_from_ling_spam(with_subject=False),
    }
    run_diagnostic(corpora)


if __name__ == "__main__":
    main()
