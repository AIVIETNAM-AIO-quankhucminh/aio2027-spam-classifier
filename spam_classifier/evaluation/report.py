import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# Numeric metrics that results_table reports (top_spam_words is left out, it is not comparable).
COMPARE_METRICS = ["accuracy", "precision","recall","f1", "tp", "tn","fp","fpr", "fn", "fnr","vocabulary_size","avg_tokens"]
CORPORA = [("enron", "Enron", "enron_test"),
           ("spamassassin", "SpamAssassin", "spamassassin_test"),
           ("ling", "Ling-Spam", "ling_spam_test")]
# Readable names for figure titles and axes; unknown keys fall back to the raw name.
DETECTOR_LABELS = {"naive_bayes_keep_all": "Naive Bayes", "word_scores": "Word-score filter"}
METRIC_LABELS = {"fpr": "False-alarm rate (FPR)", "f1": "F1", "recall": "Recall"}

def dataset_stats(emails: list) -> dict:
    """Return a dict with num_emails, num_spam, num_not_spam and num_empty_messages."""
    num_emails = 0
    num_spam = 0
    num_not_spam = 0
    num_empty_messages = 0 
    for email in emails:
        num_emails+=1
        if email.is_spam:
            num_spam+=1
        else:
            num_not_spam+=1
        if (email.message or '').strip() == '':
            num_empty_messages+=1
    return {
        'num_emails':num_emails,
        'num_spam':num_spam,
        'num_not_spam':num_not_spam,
        'num_empty_messages':num_empty_messages
    }


def top_words(counts: dict, k: int = 20) -> list:
    """Return the k words with the highest counts, as (word, count) pairs."""
    sorted_word_count = sorted(counts.items(),key = lambda x: x[1], reverse = True)
    return sorted_word_count[:k]


def results_table(results: dict) -> list:
    """Turn {detector name: metrics dict} into a list of rows, one row per detector per testset."""
    rows = []
    for detector_name, test_sets_results in results.items():
        for test_set, metrics in test_sets_results.items():
            #remove top_spam_words due to its non-comparability
            metrics_dict = {metric:metrics[metric] for metric in COMPARE_METRICS}
            row_dict={'detector_name':detector_name,'test_set':test_set}
            row_dict.update(metrics_dict)
            rows.append(row_dict)
    return rows


def summarize_seeds(rows: list) -> list:
    """Collapse per-seed rows (results_table rows plus a "seed" key) into one row per
    (detector_name, test_set) with <metric>_mean and <metric>_std for every metric.

    std is the sample standard deviation (ddof=1), so it is NaN when there is a single seed.
    """
    df = pd.DataFrame(rows)
    grouped = df.groupby(["detector_name", "test_set"], sort=False)[COMPARE_METRICS]
    mean = grouped.mean().add_suffix("_mean")
    std = grouped.std(ddof=1).add_suffix("_std")
    summary = pd.concat([mean, std], axis=1)[[f"{m}_{stat}" for m in COMPARE_METRICS for stat in ("mean", "std")]]
    return summary.reset_index().to_dict("records")


ALL_CORPORA_SCENARIO = "enron_spamassassin_ling"


def plot_cross_corpus_heatmap(summary, detector_name: str, metric: str = "fpr"):
    """Draw a 4x3 heatmap of metric (mean +/- std) for one detector: rows are the training
    scenario (Enron, SpamAssassin, Ling-Spam, all three pooled), columns the test corpus
    (Enron, SpamAssassin, Ling-Spam). A line separates the all-three row: every one of its
    cells is a corpus seen in training (its 20% split).

    summary is a DataFrame or list of dict rows from the summary CSVs of the three
    single-corpus scenarios and enron_spamassassin_ling, with an extra "scenario" column
    naming the training scenario.
    """
    df = pd.DataFrame(summary)
    df = df[df["detector_name"] == detector_name].set_index(["scenario", "test_set"])
    # The all-three row is drawn only when the summary has it (the artifact ablation trains on single corpora only).
    has_all = ALL_CORPORA_SCENARIO in df.index.get_level_values("scenario")
    train_rows = [(key, label) for key, label, _ in CORPORA] + ([(ALL_CORPORA_SCENARIO, "All three")] if has_all else [])
    mean = np.array([[df.loc[(train, test), f"{metric}_mean"] for _, _, test in CORPORA] for train, _ in train_rows])
    std = np.array([[df.loc[(train, test), f"{metric}_std"] for _, _, test in CORPORA] for train, _ in train_rows])

    fig, ax = plt.subplots(figsize=(7, 7.5))
    image = ax.imshow(mean, cmap="Blues", vmin=0, vmax=1)  # higher value, darker
    fig.colorbar(image, ax=ax, label=METRIC_LABELS.get(metric, metric))
    ax.set_xticks(range(len(CORPORA)), labels=[label for _, label, _ in CORPORA])
    ax.set_yticks(range(len(train_rows)), labels=[label for _, label in train_rows])
    if has_all:
        ax.axhline(len(CORPORA) - 0.5, color="white", linewidth=4)
    ax.set_xlabel("Tested on")
    ax.set_ylabel("Trained on")
    ax.set_title(f"{DETECTOR_LABELS.get(detector_name, detector_name)}: {METRIC_LABELS.get(metric, metric)}")
    for i in range(len(train_rows)):
        for j in range(len(CORPORA)):
            ax.text(j, i, f"{mean[i,j]:.3f} ± {std[i,j]:.3f}", ha="center", va="center",
                    color="white" if mean[i,j] > 0.5 else "black")
    fig.tight_layout()
    return fig


# Held-out corpus -> (single-corpus scenarios, pooled scenario) trained without it.
POOLED_GROUPS = [
    ("ling", ["enron", "spamassassin"], "enron_spamassassin"),
    ("spamassassin", ["enron", "ling"], "enron_ling"),
    ("enron", ["spamassassin", "ling"], "spamassassin_ling"),
]
SINGLE_COLOR = "#257de0"  # categorical slot 1
POOLED_COLOR = "#f47230"  # categorical slot 2


def plot_pooled_vs_single(summary, detector_name: str, metric: str = "fpr"):
    """Grouped bars for research question 2: for each held-out corpus, the metric (mean, with
    std error bars) when training on each other corpus alone vs on both combined.

    summary is a DataFrame or list of dict rows from the summary CSVs of all six scenarios,
    with an extra "scenario" column naming the training scenario.
    """
    df = pd.DataFrame(summary)
    df = df[df["detector_name"] == detector_name].set_index(["scenario", "test_set"])
    label = {key: name for key, name, _ in CORPORA}
    test_set = {key: test for key, _, test in CORPORA}

    fig, ax = plt.subplots(figsize=(11, 5.5))
    width, gap = 0.26, 0.02
    for g, (held_out, singles, pooled) in enumerate(POOLED_GROUPS):
        bars = [(label[s], s, SINGLE_COLOR) for s in singles]
        bars.append((" + ".join(label[s] for s in singles), pooled, POOLED_COLOR))
        for b, (bar_label, scenario, color) in enumerate(bars):
            x = g + (b - 1) * (width + gap)
            mean = df.loc[(scenario, test_set[held_out]), f"{metric}_mean"]
            std = df.loc[(scenario, test_set[held_out]), f"{metric}_std"]
            ax.bar(x, mean, width, color=color, yerr=std, capsize=3,
                   error_kw={"elinewidth": 1, "ecolor": "#555555"})
            ax.text(x, -0.03, bar_label.replace(" + ", "\n+ "), ha="center", va="top", fontsize=8,
                    color="#555555", transform=ax.get_xaxis_transform())
            if color == POOLED_COLOR:
                ax.text(x, mean + (0 if np.isnan(std) else std) + 0.02, f"{mean:.3f}", ha="center",
                        va="bottom", fontsize=9, color="#222222")
    ax.set_xticks(range(len(POOLED_GROUPS)))
    ax.set_xticklabels([f"Tested on {label[h]} (unseen)" for h, _, _ in POOLED_GROUPS], fontweight="bold")
    ax.tick_params(axis="x", length=0, pad=34)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"{METRIC_LABELS.get(metric, metric)}\n(mean ± std over seeds)")
    ax.set_title(f"{DETECTOR_LABELS.get(detector_name, detector_name)}: "
                 f"{METRIC_LABELS.get(metric, metric)} on the corpus left out of training")
    ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SINGLE_COLOR),
                       plt.Rectangle((0, 0), 1, 1, color=POOLED_COLOR)],
              labels=["Trained on one corpus", "Trained on both combined"],
              loc="upper left", frameon=False)
    fig.tight_layout()
    return fig


# Training scenario -> the corpora it trains on, in CORPORA order.
TRAINING_CORPORA = {
    "enron": ["enron"],
    "spamassassin": ["spamassassin"],
    "ling": ["ling"],
    "enron_spamassassin": ["enron", "spamassassin"],
    "enron_ling": ["enron", "ling"],
    "spamassassin_ling": ["spamassassin", "ling"],
    "enron_spamassassin_ling": ["enron", "spamassassin", "ling"],
}
# Number of training corpora -> (color, marker, legend label). Slots 1-3 pass the all-pairs check.
CORPUS_COUNT_STYLE = {
    1: (SINGLE_COLOR, "o", "That corpus alone"),
    2: (POOLED_COLOR, "s", "It + one other corpus"),
    3: ("#00b894", "D", "All three corpora"),  # categorical slot 3
}


def plot_seen_corpus_dots(summary, detector_name: str, metric: str = "f1"):
    """Dot plot for the pooled three-corpus scenario: for each corpus, the metric (mean, with
    std whiskers) on its 20% test split for every scenario that trained on it, from the corpus
    alone to all three pooled. The x-axis is zoomed to the data, since these values sit close together.

    summary is a DataFrame or list of dict rows from the summary CSVs of all seven scenarios,
    with an extra "scenario" column naming the training scenario.
    """
    df = pd.DataFrame(summary)
    df = df[df["detector_name"] == detector_name].set_index(["scenario", "test_set"])
    label = {key: name for key, name, _ in CORPORA}

    fig, ax = plt.subplots(figsize=(9, 7.5))
    to_header = transforms.blended_transform_factory(ax.transAxes, ax.transData)
    y, yticks, ylabels, lows, highs = 0, [], [], [], []
    for key, name, test_set in CORPORA:
        ax.text(-0.02, y, f"Tested on {name}", transform=to_header, ha="right", va="center",
                fontweight="bold", color="#222222")
        y += 1
        scenarios = sorted((s for s, c in TRAINING_CORPORA.items() if key in c),
                           key=lambda s: len(TRAINING_CORPORA[s]))
        for scenario in scenarios:
            color, marker, _ = CORPUS_COUNT_STYLE[len(TRAINING_CORPORA[scenario])]
            mean = df.loc[(scenario, test_set), f"{metric}_mean"]
            std = df.loc[(scenario, test_set), f"{metric}_std"]
            std = 0.0 if np.isnan(std) else std
            ax.errorbar(mean, y, xerr=std, fmt=marker, color=color, markersize=8, markeredgecolor="white",
                        markeredgewidth=1, ecolor=color, elinewidth=2, capsize=3)
            if len(TRAINING_CORPORA[scenario]) == 3:
                ax.annotate(f"{mean:.3f}", (mean + std, y), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=9, color="#222222")
            yticks.append(y)
            ylabels.append(" + ".join(label[c] for c in TRAINING_CORPORA[scenario]))
            lows.append(mean - std)
            highs.append(mean + std)
            y += 1
        y += 0.5  # gap between test corpora

    pad = max(0.01, 0.1 * (max(highs) - min(lows)))
    ax.set_xlim(max(0.0, min(lows) - pad), min(1.0, max(highs) + 3 * pad))  # room for the value label
    ax.set_ylim(y - 0.5, -0.75)  # top to bottom
    ax.set_yticks(yticks, labels=ylabels, fontsize=9, color="#555555")
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"{METRIC_LABELS.get(metric, metric)} on the corpus's 20% test split (mean ± std over seeds)")
    ax.set_title(f"{DETECTOR_LABELS.get(detector_name, detector_name)}: "
                 f"{METRIC_LABELS.get(metric, metric)} on corpora seen in training")
    ax.xaxis.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker=m, color=c, linestyle="none", markersize=8)
                       for c, m, _ in CORPUS_COUNT_STYLE.values()],
              labels=[l for _, _, l in CORPUS_COUNT_STYLE.values()], title="Trained on",
              loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=9, title_fontsize=9)
    fig.tight_layout()
    return fig


# Metrics where a lower value is better; model comparisons flip their sign so positive = first model better.
LOWER_IS_BETTER = {"fpr", "fnr"}
SEEN_COLOR = "#257de0"    # categorical slot 1
UNSEEN_COLOR = "#f47230"  # categorical slot 2
DIVERGING = LinearSegmentedColormap.from_list("model_advantage", ["#ec4647", "#efefef", "#257de0"])


def scenario_label(scenario: str) -> str:
    """Readable name of a training scenario, e.g. "Enron + Ling-Spam"."""
    label = {key: name for key, name, _ in CORPORA}
    return " + ".join(label[c] for c in TRAINING_CORPORA[scenario])


def paired_model_advantage(raw, metric: str, model_a: str = "naive_bayes_keep_all",
                           model_b: str = "word_scores") -> pd.DataFrame:
    """Per (scenario, test_set): how much better model_a is than model_b on metric, paired by seed.

    raw is a DataFrame or list of per-seed rows (the raw results CSVs) with an extra "scenario"
    column. Both models are tested on the same split for a seed, so the difference is taken per
    seed first. advantage is model_a - model_b, or model_b - model_a for LOWER_IS_BETTER metrics,
    so a positive value always means model_a is better. Returns columns scenario, test_set,
    advantage_mean, advantage_std, a_wins (seeds where model_a is strictly better) and seeds.
    """
    df = pd.DataFrame(raw)
    keys = ["scenario", "test_set", "seed"]
    a = df[df["detector_name"] == model_a].set_index(keys)[metric]
    b = df[df["detector_name"] == model_b].set_index(keys)[metric]
    diff = (b - a) if metric in LOWER_IS_BETTER else (a - b)
    grouped = diff.dropna().groupby(level=["scenario", "test_set"], sort=False)
    return pd.DataFrame({
        "advantage_mean": grouped.mean(),
        "advantage_std": grouped.std(ddof=1),
        "a_wins": grouped.apply(lambda d: int((d > 0).sum())),
        "seeds": grouped.size(),
    }).reset_index()


def plot_model_difference_heatmap(raw, metric: str = "f1", model_a: str = "naive_bayes_keep_all",
                                  model_b: str = "word_scores"):
    """Heatmap of model_a's advantage over model_b (mean +/- std of the per-seed paired difference):
    rows are the seven training scenarios, columns the test corpus. Blue = model_a better,
    red = model_b better, gray = no difference. Each cell also shows in how many seeds model_a
    won; outlined cells test on a corpus seen in training (its 20% split).

    raw is as for paired_model_advantage.
    """
    adv = paired_model_advantage(raw, metric, model_a, model_b).set_index(["scenario", "test_set"])
    scenarios = [s for s in TRAINING_CORPORA if s in adv.index.get_level_values("scenario")]
    mean = np.array([[adv.loc[(s, t), "advantage_mean"] for _, _, t in CORPORA] for s in scenarios])
    std = np.array([[adv.loc[(s, t), "advantage_std"] for _, _, t in CORPORA] for s in scenarios])
    wins = np.array([[adv.loc[(s, t), "a_wins"] for _, _, t in CORPORA] for s in scenarios])
    seeds = np.array([[adv.loc[(s, t), "seeds"] for _, _, t in CORPORA] for s in scenarios])
    limit = max(np.nanmax(np.abs(mean)), 1e-3)
    name_a, name_b = DETECTOR_LABELS.get(model_a, model_a), DETECTOR_LABELS.get(model_b, model_b)
    metric_label = METRIC_LABELS.get(metric, metric)

    fig, ax = plt.subplots(figsize=(9, 8.5))
    image = ax.imshow(mean, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    bar = fig.colorbar(image, ax=ax)
    bar.set_label(f"{name_a} advantage")
    ax.set_xticks(range(len(CORPORA)), labels=[label for _, label, _ in CORPORA])
    ax.set_yticks(range(len(scenarios)), labels=[scenario_label(s) for s in scenarios])
    ax.set_xlabel("Tested on")
    ax.set_ylabel("Trained on")
    ax.set_title(f"{name_a} vs {name_b}: {metric_label}\n"
                 f"blue = {name_a} better, red = {name_b} better; paired difference per seed (mean ± std)\n"
                 f"k/n = seeds where {name_a} is better; outlined = tested on a corpus seen in training",
                 fontsize=9)
    for i, scenario in enumerate(scenarios):
        for j, (key, _, _) in enumerate(CORPORA):
            color = "white" if abs(mean[i, j]) > 0.6 * limit else "#222222"
            value = 0.0 if abs(mean[i, j]) < 0.0005 else mean[i, j]  # no "-0.000"
            ax.text(j, i - 0.12, f"{value:+.3f} ± {std[i, j]:.3f}", ha="center", va="center",
                    color=color, fontsize=9)
            ax.text(j, i + 0.2, f"{wins[i, j]}/{seeds[i, j]}", ha="center", va="center", color=color, fontsize=8)
            if key in TRAINING_CORPORA[scenario]:
                inset = 0.06  # inset so neighboring outlines do not merge into a grid
                ax.add_patch(plt.Rectangle((j - 0.5 + inset, i - 0.5 + inset), 1 - 2 * inset, 1 - 2 * inset,
                                           fill=False, edgecolor="#222222", linewidth=1.5))
    fig.tight_layout()
    return fig


def plot_model_scatter(summary, model_a: str = "naive_bayes_keep_all", model_b: str = "word_scores",
                       metrics: tuple = ("f1", "fpr"), min_gap: float = 0.04):
    """One panel per metric: each (scenario, test set) cell is a point at (model_b, model_a) means.
    Points off the y = x line are where the models differ; those at least min_gap from it are named,
    largest gap first, skipping a point that sits next to one already named.
    Color and marker show whether the test corpus was seen in training.

    summary is a DataFrame or list of dict rows from the summary CSVs, with an extra "scenario" column.
    """
    df = pd.DataFrame(summary)
    label = {test: name for _, name, test in CORPORA}
    corpus_of = {test: key for key, _, test in CORPORA}
    name_a, name_b = DETECTOR_LABELS.get(model_a, model_a), DETECTOR_LABELS.get(model_b, model_b)

    fig, axes = plt.subplots(1, len(metrics), figsize=(6.2 * len(metrics), 6.4))
    axes = np.atleast_1d(axes)
    for ax, metric in zip(axes, metrics):
        a = df[df["detector_name"] == model_a].set_index(["scenario", "test_set"])[f"{metric}_mean"]
        b = df[df["detector_name"] == model_b].set_index(["scenario", "test_set"])[f"{metric}_mean"]
        points = pd.DataFrame({"a": a, "b": b}).dropna()
        seen = np.array([corpus_of[t] in TRAINING_CORPORA[s] for s, t in points.index])
        ax.plot([0, 1], [0, 1], color="#999999", linewidth=1, linestyle="--", zorder=1)
        for mask, color, marker, name in [(seen, SEEN_COLOR, "o", "Tested on a corpus seen in training"),
                                          (~seen, UNSEEN_COLOR, "s", "Tested on an unseen corpus")]:
            ax.scatter(points["b"][mask], points["a"][mask], s=64, color=color, marker=marker,
                       edgecolors="white", linewidths=1.5, label=name, zorder=3)
        gap = (points["a"] - points["b"]).abs()
        chosen = []
        for key in gap[gap >= min_gap].sort_values(ascending=False).index:
            if all(abs(points.loc[key, "a"] - points.loc[c, "a"]) > 0.06 or
                   abs(points.loc[key, "b"] - points.loc[c, "b"]) > 0.06 for c in chosen):
                chosen.append(key)
        labelled = points.loc[chosen].sort_values("a", ascending=False)
        # alternate above / below, top to bottom, and put labels on the open side of the diagonal
        for k, ((scenario, test_set), row) in enumerate(labelled.iterrows()):
            right = row["b"] < 0.6
            ax.annotate(f"{scenario_label(scenario)} → {label[test_set]}", (row["b"], row["a"]),
                        xytext=(18 if right else -18, 18 if k % 2 == 0 else -22), textcoords="offset points",
                        ha="left" if right else "right", va="center", fontsize=8, color="#222222",
                        arrowprops={"arrowstyle": "-", "color": "#999999", "linewidth": 0.8})
        better = "lower" if metric in LOWER_IS_BETTER else "higher"
        above = name_a if metric not in LOWER_IS_BETTER else name_b
        ax.text(0.03, 0.97, f"{better} is better\nabove the line: {above} better", transform=ax.transAxes,
                va="top", fontsize=8, color="#555555")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{name_b} {METRIC_LABELS.get(metric, metric)}")
        ax.set_ylabel(f"{name_a} {METRIC_LABELS.get(metric, metric)}")
        ax.set_title(METRIC_LABELS.get(metric, metric))
        ax.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle(f"{name_a} vs {name_b}: one point per training scenario and test set (mean over seeds)")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(metrics:dict):
    "Draw confusion matrix with numbers of tp,tn,fp,fn using matplotlib"
    fig, ax = plt.subplots(figsize=(8,8))

    cm = np.array([[metrics['tn'],metrics['fp']],
                   [metrics['fn'],metrics['tp']]])

    ax.imshow(cm,cmap = 'Blues') #cmap mean highest value dark blue, lower value with lighter blue)

    ax.set_xticks([0, 1], labels=["Not spam", "Spam"])   # trục ngang: thay số 0,1 bằng chữ
    ax.set_yticks([0, 1], labels=["Not spam", "Spam"])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion matrix')

    ax.text(1, 0, f"FP: {cm[0,1]}", ha="center", va="center")
    ax.text(1, 1, f"TP: {cm[1,1]}", ha="center", va="center")
    ax.text(0, 0, f"TN: {cm[0,0]}", ha="center", va="center")
    ax.text(0, 1, f"FN: {cm[1,0]}", ha="center", va="center")

    fig.tight_layout()
    return fig



