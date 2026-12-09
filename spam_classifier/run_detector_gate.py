"""Run with: uv run python -m spam_classifier.run_detector_gate

Validates the artifact detector (ArtifactPreprocessor) against the hand labels in
docs/experiment_results/fp_diagnostic/to_label_top.csv. A labeled token is a "hit" when the detector
removes at least HIT_THRESHOLD of its occurrences over the pooled corpora (body text only). Tokens labeled
artifact or format_boilerplate are the positives; the gate passes when precision >= PRECISION_GATE.
"""
from collections import Counter
from pathlib import Path
import pandas as pd

from .preprocessing import Preprocessor, ArtifactPreprocessor
from .dataset import load_emails_from_enron, load_emails_from_spamassasin_dataset, load_emails_from_ling_spam
from .artifact_ablation import count_tokens

FP_DIAGNOSTIC_DIR = Path("docs/experiment_results/fp_diagnostic")
LABELS_PATH = FP_DIAGNOSTIC_DIR / "to_label_top.csv"
OUTPUT_PATH = FP_DIAGNOSTIC_DIR / "detector_gate.csv"
HIT_THRESHOLD = 0.5
PRECISION_GATE = 0.80
POSITIVE_LABELS = {"artifact", "format_boilerplate"}


def score_detector(labeled: list[dict], base_counts: Counter, art_counts: Counter,
                   hit_threshold: float = HIT_THRESHOLD, precision_gate: float = PRECISION_GATE) -> dict:
    """Score the detector on labeled tokens ({"token", "label"}; blank labels are skipped).

    frac_removed = 1 - art_count / base_count (0 for a token never seen). Returns a dict with
    rows (token, label, frac_removed, hit, positive), precision, recall (None when undefined),
    n_per_label, false_hits (hits that are not positive), missed (positives that are not hits) and passed.
    """
    rows = []
    for item in labeled:
        label = str(item.get("label") or "").strip()
        if not label or label == "nan":
            continue
        token = item["token"]
        base = base_counts.get(token, 0)
        frac = 1 - art_counts.get(token, 0) / base if base else 0.0
        rows.append({"token": token, "label": label, "frac_removed": frac,
                     "hit": frac >= hit_threshold, "positive": label in POSITIVE_LABELS})
    hits = [r for r in rows if r["hit"]]
    positives = [r for r in rows if r["positive"]]
    true_hits = [r for r in hits if r["positive"]]
    precision = len(true_hits) / len(hits) if hits else None
    recall = len(true_hits) / len(positives) if positives else None
    return {
        "rows": rows,
        "precision": precision,
        "recall": recall,
        "n_per_label": dict(Counter(r["label"] for r in rows)),
        "false_hits": [r for r in hits if not r["positive"]],
        "missed": [r for r in positives if not r["hit"]],
        "passed": precision is not None and precision >= precision_gate,
    }


def fmt(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def main():
    labeled = pd.read_csv(LABELS_PATH, keep_default_na=False).to_dict("records")
    emails = (load_emails_from_enron(with_subject=False) + load_emails_from_spamassasin_dataset()
              + load_emails_from_ling_spam(with_subject=False))
    result = score_detector(labeled, count_tokens(Preprocessor([]), emails), count_tokens(ArtifactPreprocessor([]), emails))
    pd.DataFrame(result["rows"]).to_csv(OUTPUT_PATH, index=False)
    print(f"Labeled tokens: {len(result['rows'])}, per label: {result['n_per_label']}")
    print(f"Precision: {fmt(result['precision'])}, recall: {fmt(result['recall'])} (hit = frac_removed >= {HIT_THRESHOLD})")
    print(f"Gate (precision >= {PRECISION_GATE}): {'PASS' if result['passed'] else 'FAIL'}")
    print("False hits (removed but not artifact/format_boilerplate):")
    for r in result["false_hits"]:
        print(f"  {r['token']} ({r['label']}, frac_removed={r['frac_removed']:.2f})")
    print("Missed positives (artifact/format_boilerplate not removed):")
    for r in result["missed"]:
        print(f"  {r['token']} ({r['label']}, frac_removed={r['frac_removed']:.2f})")
    print(f"Per-token rows written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
