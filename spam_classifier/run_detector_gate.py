"""Run with: uv run python -m spam_classifier.run_detector_gate

Validates the artifact detector (ArtifactPreprocessor) against the hand labels in
docs/experiment_results/fp_diagnostic/to_label_top.csv. A labeled token is a "hit" when the detector
removes at least HIT_THRESHOLD of its occurrences over the pooled corpora (body text only). Tokens labeled
artifact or format_boilerplate are the positives. That token-level score is a recall reference only.

The precision gate is on removed spans: the hand labels (y/n in `correct`) of span_audit.csv, per step, weighted
by each step's share of removed tokens (span_audit_step_shares.csv); it passes when weighted precision >= PRECISION_GATE.
"""
from collections import Counter
from pathlib import Path
import pandas as pd

from .preprocessing import Preprocessor, ArtifactPreprocessor
from .dataset import load_emails_from_enron, load_emails_from_spamassasin_dataset, load_emails_from_ling_spam
from .artifact_ablation import count_tokens
from .run_span_audit import AUDIT_PATH, SHARES_PATH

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


def score_spans(labeled: list[dict], token_shares: dict, precision_gate: float = PRECISION_GATE) -> dict:
    """Score the detector on labeled audit spans ({"step", "correct"}; only y/n, any case, count).

    Per-step precision = y / (y + n). Overall precision weights each labeled step by token_shares[step]
    (removed-token share), renormalised over the labeled steps; steps without labels are excluded.
    Returns per_step {step: {n_labeled, n_correct, precision, share}}, unlabeled_steps, precision and
    passed (both None when no span is labeled or the labeled steps have no removed tokens).
    """
    n_labeled, n_correct = Counter(), Counter()
    for item in labeled:
        answer = str(item.get("correct") or "").strip().lower()
        if answer in ("y", "n"):
            n_labeled[item["step"]] += 1
            n_correct[item["step"]] += answer == "y"
    per_step = {step: {"n_labeled": n, "n_correct": n_correct[step], "precision": n_correct[step] / n,
                       "share": token_shares.get(step, 0.0)} for step, n in n_labeled.items()}
    total_share = sum(v["share"] for v in per_step.values())
    precision = sum(v["share"] * v["precision"] for v in per_step.values()) / total_share if total_share else None
    return {"per_step": per_step, "unlabeled_steps": sorted(set(token_shares) - set(per_step)), "precision": precision,
            "passed": None if precision is None else precision >= precision_gate}


def span_report(result: dict, precision_gate: float = PRECISION_GATE) -> list[str]:
    """Lines to print for a score_spans result."""
    if result["precision"] is None:
        return ["No span labels yet — gate not evaluated"]
    lines = [f"  {step}: precision {v['precision']:.3f} ({v['n_correct']}/{v['n_labeled']}), removed-token share {v['share']:.3f}"
             for step, v in result["per_step"].items()]
    if result["unlabeled_steps"]:
        lines.append(f"  No labels for {', '.join(result['unlabeled_steps'])}: excluded from the weighting")
    lines.append(f"Weighted span precision: {result['precision']:.3f}")
    lines.append(f"Gate (weighted span precision >= {precision_gate}): {'PASS' if result['passed'] else 'FAIL'}")
    return lines


def fmt(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def main():
    print("Span-level (precision gate)")
    if AUDIT_PATH.exists() and SHARES_PATH.exists():
        shares = pd.read_csv(SHARES_PATH).set_index("step")["token_share"].to_dict()
        result = score_spans(pd.read_csv(AUDIT_PATH, keep_default_na=False).to_dict("records"), shares)
    else:
        result = score_spans([], {})
    print("\n".join(span_report(result)))

    print("Token-level (recall reference)")
    labeled = pd.read_csv(LABELS_PATH, keep_default_na=False).to_dict("records") if LABELS_PATH.exists() else []
    if not any(str(r.get("label") or "").strip() for r in labeled):
        print("No token labels")
        return
    emails = (load_emails_from_enron(with_subject=False) + load_emails_from_spamassasin_dataset()
              + load_emails_from_ling_spam(with_subject=False))
    result = score_detector(labeled, count_tokens(Preprocessor([]), emails), count_tokens(ArtifactPreprocessor([]), emails))
    pd.DataFrame(result["rows"]).to_csv(OUTPUT_PATH, index=False)
    print(f"Labeled tokens: {len(result['rows'])}, per label: {result['n_per_label']}")
    print(f"Precision: {fmt(result['precision'])}, recall: {fmt(result['recall'])} (hit = frac_removed >= {HIT_THRESHOLD})")
    print("False hits (removed but not artifact/format_boilerplate):")
    for r in result["false_hits"]:
        print(f"  {r['token']} ({r['label']}, frac_removed={r['frac_removed']:.2f})")
    print("Missed positives (artifact/format_boilerplate not removed):")
    for r in result["missed"]:
        print(f"  {r['token']} ({r['label']}, frac_removed={r['frac_removed']:.2f})")
    print(f"Per-token rows written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
