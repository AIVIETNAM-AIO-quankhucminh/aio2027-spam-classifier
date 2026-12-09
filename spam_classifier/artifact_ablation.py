import random
from collections import Counter, defaultdict

from .preprocessing import Preprocessor, ArtifactPreprocessor


def count_tokens(preprocessor, emails: list) -> Counter:
    counts = Counter()
    for email in emails:
        counts.update(preprocessor.tokenize(email))
    return counts


def frequency_matched_control(train_emails: list, seed: int, scenario: str) -> tuple[list[str], dict]:
    """Pick the words the random-control arm removes: as many as the artifact arm eliminates from the vocabulary,
    matched per frequency bin floor(log2(training count)), drawn uniformly from tokens the artifact arm keeps.

    Returns (sorted control words, stats). Deterministic for (seed, scenario). stats:
    n_removed_vocab, n_control_vocab, shortfall (removed tokens with no candidate left in their bin),
    artifact_occurrence_share (share of base token occurrences the artifact arm removes) and
    control_occurrence_share (same for the control words).
    """
    base_counts = count_tokens(Preprocessor([]), train_emails)
    art_counts = count_tokens(ArtifactPreprocessor([]), train_emails)
    removed = set(base_counts) - set(art_counts)
    total = sum(base_counts.values())

    def bin_of(token):
        return base_counts[token].bit_length() - 1  # floor(log2(count)) for count >= 1

    removed_per_bin = Counter(bin_of(t) for t in removed)
    candidates = defaultdict(list)
    for token in sorted(set(base_counts) - removed):
        candidates[bin_of(token)].append(token)

    rng = random.Random(f"{seed}:{scenario}")
    control, shortfall = [], 0
    for bin_id in sorted(removed_per_bin):
        pool = candidates[bin_id]
        k = min(removed_per_bin[bin_id], len(pool))
        shortfall += removed_per_bin[bin_id] - k
        control += rng.sample(pool, k)

    stats = {
        "n_removed_vocab": len(removed),
        "n_control_vocab": len(control),
        "shortfall": shortfall,
        "artifact_occurrence_share": 1 - sum(art_counts.values()) / total if total else 0.0,
        "control_occurrence_share": sum(base_counts[t] for t in control) / total if total else 0.0,
    }
    return sorted(control), stats
