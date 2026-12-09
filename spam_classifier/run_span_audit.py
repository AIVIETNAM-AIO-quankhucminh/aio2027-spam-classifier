"""Run with: uv run python -m spam_classifier.run_span_audit

Cleans every email (body only) of the three corpora with ArtifactPreprocessor's steps, records each removed
span and writes a stratified random sample (SPANS_PER_STEP per step, pooled over the corpora) to
docs/experiment_results/fp_diagnostic/span_audit.csv for hand labeling (fill `correct` with y/n), plus
span_audit_step_shares.csv with each step's removed spans and removed tokens. run_detector_gate scores the labels.
"""
import random
from pathlib import Path
import pandas as pd

from .preprocessing import Preprocessor, STEPS, clean_with_spans
from .dataset import load_emails_from_enron, load_emails_from_spamassasin_dataset, load_emails_from_ling_spam

FP_DIAGNOSTIC_DIR = Path("docs/experiment_results/fp_diagnostic")
AUDIT_PATH = FP_DIAGNOSTIC_DIR / "span_audit.csv"
SHARES_PATH = FP_DIAGNOSTIC_DIR / "span_audit_step_shares.csv"
SPANS_PER_STEP = 30
SEED = 0
MAX_TEXT = 200
CONTEXT_CHARS = 60
AUDIT_COLUMNS = ["span_id", "step", "corpus", "removed_text", "context", "correct"]


def _one_line(text: str, limit: int | None = None) -> str:
    text = " ".join(text.split())
    return text if limit is None else text[:limit]


def _context(raw: str, removed: str) -> str:
    """About CONTEXT_CHARS of raw text on each side of the first occurrence of removed, "" when not found."""
    pos = raw.find(removed) if removed else -1
    if pos < 0:
        return ""
    return _one_line(raw[max(0, pos - CONTEXT_CHARS):pos + len(removed) + CONTEXT_CHARS])


def audit_spans(emails_by_corpus: dict, per_step: int = SPANS_PER_STEP, seed: int = SEED) -> tuple[list[dict], dict]:
    """Sample removed spans uniformly per step over all corpora (reservoir sampling, random.Random(seed)).

    Returns (samples, shares). samples: dicts with the AUDIT_COLUMNS (correct blank), at most per_step per step,
    ordered by step. shares: {step: {"n_spans", "n_tokens"}} over all removed spans; tokens are the base
    Preprocessor tokens of the removed text.
    """
    rng = random.Random(seed)
    base = Preprocessor([])
    reservoirs = {step: [] for step in STEPS}
    shares = {step: {"n_spans": 0, "n_tokens": 0} for step in STEPS}
    for corpus, emails in emails_by_corpus.items():
        for email in emails:
            raw = email.get_text()
            for step, removed in clean_with_spans(raw)[1]:
                shares[step]["n_spans"] += 1
                shares[step]["n_tokens"] += len(base.tokenize_text(removed))
                reservoir, seen = reservoirs[step], shares[step]["n_spans"]
                slot = len(reservoir) if len(reservoir) < per_step else rng.randrange(seen)
                if slot < per_step:
                    row = {"step": step, "corpus": corpus, "removed_text": _one_line(removed, MAX_TEXT),
                           "context": _context(raw, removed), "correct": ""}
                    if slot == len(reservoir):
                        reservoir.append(row)
                    else:
                        reservoir[slot] = row
    samples = [row for step in STEPS for row in reservoirs[step]]
    for i, row in enumerate(samples, 1):
        row["span_id"] = i
    return [{c: row[c] for c in AUDIT_COLUMNS} for row in samples], shares


def share_rows(shares: dict) -> list[dict]:
    total = sum(v["n_tokens"] for v in shares.values())
    return [{"step": step, "n_spans": v["n_spans"], "n_tokens": v["n_tokens"],
             "token_share": v["n_tokens"] / total if total else 0.0} for step, v in shares.items()]


def has_labels(path: Path) -> bool:
    """True when the audit csv exists and any `correct` value is non-blank."""
    if not path.exists():
        return False
    correct = pd.read_csv(path, keep_default_na=False, dtype=str).get("correct", pd.Series(dtype=str))
    return bool(correct.str.strip().ne("").any())


def write_audit(samples: list[dict], shares: dict, audit_path: Path = AUDIT_PATH, shares_path: Path = SHARES_PATH) -> bool:
    """Write both csvs; refuse (print, return False) when audit_path already holds labels."""
    if has_labels(audit_path):
        print(f"{audit_path} already has labels in `correct`; not overwriting. Move or delete it to resample.")
        return False
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(samples, columns=AUDIT_COLUMNS).to_csv(audit_path, index=False)
    pd.DataFrame(share_rows(shares)).to_csv(shares_path, index=False)
    return True


def main():
    if has_labels(AUDIT_PATH):  # fail before the slow corpus load
        write_audit([], {})
        return
    emails = {"enron": load_emails_from_enron(with_subject=False),
              "spamassassin": load_emails_from_spamassasin_dataset(),
              "ling": load_emails_from_ling_spam(with_subject=False)}
    samples, shares = audit_spans(emails)
    write_audit(samples, shares)
    print(f"Wrote {len(samples)} spans to {AUDIT_PATH} and step shares to {SHARES_PATH}")
    for row in share_rows(shares):
        print(f"  {row['step']}: {row['n_spans']} spans, {row['n_tokens']} tokens ({row['token_share']:.3f})")


if __name__ == "__main__":
    main()
