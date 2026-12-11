"""Run with: uv run streamlit run app.py."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from spam_classifier.dataset import Email, load_emails_from_enron, split_emails
from spam_classifier.evaluation.report import (
    dataset_stats, plot_confusion_matrix, results_table, top_words,
)
from spam_classifier.preprocessing.word_lists import FILLER_PATHS
from spam_classifier.run_experiments import SCENARIOS, SEEDS, build_filters, run_experiments


ROOT = Path(__file__).resolve().parent
ENRON_CSV = ROOT / "data/raw/enron_spam_data.csv"
RESULTS_DIR = ROOT / "docs/experiment_results"
DEMO_SEED = SEEDS[0]


def file_version(paths) -> tuple:
    """Invalidate Streamlit caches when local data or exported results change."""
    return tuple(
        (str(path), path.stat().st_mtime_ns, path.stat().st_size)
        for path in sorted(paths) if path.is_file()
    )


@st.cache_resource(show_spinner="Loading and splitting the email CSV...")
def load_data(version: tuple = ()) -> tuple[list[Email], list[Email]]:
    """Use body-only deduplication and the first seed of the current CLI."""
    if not ENRON_CSV.is_file():
        raise FileNotFoundError(
            "Email CSV not found. Download and extract Enron-Spam to "
            "data/raw/enron_spam_data.csv, then rerun the app. See README.md > Data."
        )
    return split_emails(
        load_emails_from_enron(str(ENRON_CSV), with_subject=False), seed=DEMO_SEED,
    )


@st.cache_resource(show_spinner="Training the demo detectors...")
def load_detectors(version: tuple = ()) -> tuple:
    """Fit both cleaned detectors using the shared experiment configuration."""
    train_emails, _ = load_data(version)
    filters_enron = build_filters(all_variants=True)[0]
    detectors = (
        filters_enron["word_scores_cleaned"], filters_enron["naive_bayes_cleaned"],
    )
    for detector in detectors:
        detector.fit(train_emails)
    return detectors


def show_demo(word_filter, bayes_filter):
    """Classify a pasted email and display confidence in the predicted class."""
    st.header("Try an email")
    st.caption(
        f"Cleaned Word score and Naive Bayes · Enron training split · seed {DEMO_SEED}. "
        "Training uses body text only, as in the CLI; both pasted fields are scored."
    )
    with st.form("email_demo"):
        subject = st.text_input("Subject")
        body = st.text_area("Body", height=200)
        submitted = st.form_submit_button("Classify email")
    if submitted:
        st.session_state["demo_email"] = Email(subject=subject, message=body)
    email = st.session_state.get("demo_email")
    if email is None:
        return

    detectors = [
        ("Word score (cleaned)", word_filter, word_filter.score),
        ("Naive Bayes (cleaned)", bayes_filter, bayes_filter.spam_probability),
    ]
    for column, (name, detector, score) in zip(st.columns(2), detectors):
        is_spam, _ = detector.predict(email)
        spam_score = score(email)
        confidence = spam_score if is_spam else 1.0 - spam_score
        with column:
            st.subheader(name)
            st.metric("Verdict", "Spam" if is_spam else "Not spam")
            st.metric("Confidence", f"{confidence:.1%}")
    st.caption("Confidence is the score for the predicted class, not a calibrated guarantee.")
    st.subheader("Top spam words in this email")
    words = word_filter.top_spam_words(email)
    if words:
        st.dataframe(
            pd.DataFrame([(word, f"{score:.1%}") for word, score in words],
                         columns=["Word", "Spam score"]),
            hide_index=True,
        )
    else:
        st.info("No known words remain after cleaning. The word-score verdict is Not spam.")


@st.cache_data(show_spinner="Running the local Enron experiment report...")
def load_report(version: tuple = ()) -> dict:
    """Use the CLI runner without writing vocabularies or changing demo filters."""
    train_emails, test_emails = load_data(version)
    filters_enron = build_filters(all_variants=True)[0]
    return run_experiments(
        filters_enron, train_emails, {"enron_test": test_emails},
        scenario="enron", save_vocab=False,
    )


@st.cache_data(show_spinner=False)
def load_saved_report(version: tuple) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the team's exported five-seed CSVs, leaving all artifacts untouched."""
    tables = []
    for folder, prefix in (("summary", "summary"), ("raw", "results")):
        frames = []
        for scenario, _ in SCENARIOS:
            path = RESULTS_DIR / folder / f"{prefix}_{scenario}.csv"
            if path.is_file():
                frames.append(pd.read_csv(path).assign(scenario=scenario))
        tables.append(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame())
    return tuple(tables)


def show_confusion_matrix(metrics):
    """Show absolute and row-normalized confusion matrices side by side."""
    count_fig = plot_confusion_matrix(metrics)
    matrix = pd.DataFrame(
        [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
        index=["Not spam", "Spam"], columns=["Not spam", "Spam"], dtype=float,
    )
    row_totals = matrix.sum(axis=1).replace(0, 1)
    percent = matrix.div(row_totals, axis=0)
    percent_fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(percent.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    ax.set_title("Confusion matrix (%)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(range(2), matrix.columns)
    ax.set_yticks(range(2), matrix.index)
    for row in range(2):
        for col in range(2):
            ax.text(col, row, f"{percent.iloc[row, col]:.1%}",
                    ha="center", va="center", color="white" if percent.iloc[row, col] > .5 else "black")
    percent_fig.colorbar(image, ax=ax, fraction=.046, pad=.04)
    try:
        left, right = st.columns(2)
        with left:
            st.pyplot(count_fig, clear_figure=False)
        with right:
            st.pyplot(percent_fig, clear_figure=False)
    finally:
        plt.close(count_fig)
        plt.close(percent_fig)


def _metric_style(frame: pd.DataFrame):
    """Format probability/rate columns as percentages without changing data."""
    rate_names = {"accuracy", "precision", "recall", "f1", "fpr", "fnr"}
    formats = {}
    for column in frame.columns:
        base = str(column)
        for suffix in ("_mean", "_std"):
            if base.endswith(suffix):
                base = base[:-len(suffix)]
        if base in rate_names:
            formats[column] = "{:.2%}"
    return frame.style.format(formats)


def show_saved_report():
    """Present the latest committed tables and PNG charts, rather than old HTMLs."""
    st.subheader("Team experiment results")
    st.caption(
        "Source: docs/experiment_results/ · six training scenarios · seeds 1–5 · "
        "body text only. Summary columns are mean and sample standard deviation. "
        "A training corpus is tested on its held-out 20%; an unseen corpus is tested in full. "
        "These saved runs compare keep-all models; the live demo uses cleaned models. "
        "Saved results are a snapshot and may differ from retraining with current code or data."
    )
    summary, raw = load_saved_report(file_version([
        *RESULTS_DIR.glob("summary/summary_*.csv"),
        *RESULTS_DIR.glob("raw/results_*.csv"),
    ]))
    if summary.empty:
        st.info("No exported summary CSVs found in docs/experiment_results/summary/.")
        return
    scenario = st.selectbox("Training scenario", summary["scenario"].unique(), key="scenario")
    selected = (summary[summary["scenario"] == scenario]
                .drop(columns="scenario").reset_index(drop=True))
    st.dataframe(_metric_style(selected), hide_index=True)
    st.download_button("Download summary CSV", selected.to_csv(index=False),
                       file_name=f"summary_{scenario}.csv", mime="text/csv")

    st.subheader("Confusion matrix from a saved run")
    st.caption("Integer counts from one seed, rather than averaged confusion counts.")
    if raw.empty or scenario not in raw["scenario"].values:
        st.info("The per-seed CSV is missing for this scenario.")
    else:
        rows = raw[raw["scenario"] == scenario]
        seed = st.selectbox("Seed", sorted(rows["seed"].unique()), key="saved_seed")
        rows = rows[rows["seed"] == seed]
        detector = st.selectbox("Detector", rows["detector_name"].unique(), key="saved_detector")
        rows = rows[rows["detector_name"] == detector]
        test_set = st.selectbox("Test set", rows["test_set"].unique(), key="saved_test_set")
        row = rows[rows["test_set"] == test_set].iloc[0]
        st.dataframe(_metric_style(pd.DataFrame([row]).drop(columns="scenario")), hide_index=True)
        show_confusion_matrix({key: int(row[key]) for key in ("tp", "tn", "fp", "fn")})

    st.subheader("Team charts")
    figures = sorted((RESULTS_DIR / "figures").glob("*.png"))
    if figures:
        names = [path.name for path in figures]
        first, second = st.columns(2)
        with first:
            figure = st.selectbox("Chart 1", names, key="chart")
            st.image(str(RESULTS_DIR / "figures" / figure), use_container_width=True)
            st.caption(f"Source: docs/experiment_results/figures/{figure}")
        with second:
            figure_2 = st.selectbox("Chart 2", names, index=min(1, len(names) - 1), key="chart_2")
            st.image(str(RESULTS_DIR / "figures" / figure_2), use_container_width=True)
            st.caption(f"Source: docs/experiment_results/figures/{figure_2}")
    else:
        st.info("No exported PNG charts found in docs/experiment_results/figures/.")


def show_report(version: tuple = ()):
    """Show local dataset context, saved research, and an optional cached rerun."""
    st.header("Experiment report")
    train_emails, test_emails = load_data(version)
    word_filter, _ = load_detectors(version)
    st.subheader("Local Enron dataset statistics")
    st.caption(f"Body-only deduplication · stratified 80/20 split · seed {DEMO_SEED}.")
    stats = {
        "Full (deduplicated)": dataset_stats(train_emails + test_emails),
        "Train": dataset_stats(train_emails), "Test": dataset_stats(test_emails),
    }
    stats_frame = pd.DataFrame.from_dict(stats, orient="index")
    for label in ("spam", "not_spam", "empty_messages"):
        stats_frame[f"{label}_pct"] = (
            stats_frame[f"num_{label}"] / stats_frame["num_emails"].replace(0, 1)
        )
    st.dataframe(_metric_style(stats_frame).format({
        "spam_pct": "{:.2%}", "not_spam_pct": "{:.2%}", "empty_messages_pct": "{:.2%}"
    }))
    st.subheader("Most frequent training words (cleaned)")
    for column, label, counts in zip(
        st.columns(2), ("Spam", "Not spam"),
        (word_filter.spam_counts, word_filter.normal_counts),
    ):
        with column:
            st.write(label)
            words = pd.DataFrame(top_words(counts), columns=["Word", "Count"])
            words["Share"] = words["Count"] / max(float(sum(counts.values())), 1.0)
            st.dataframe(words.style.format({"Share": "{:.2%}"}), hide_index=True)

    show_saved_report()
    st.subheader("Rerun the local Enron report")
    st.caption(
        f"Optional: run all eight current variants on the same seed-{DEMO_SEED} split as the demo. "
        "Results are cached for subsequent comparisons. "
        "This is one local seed, not the saved five-seed summary."
    )
    if st.button("Run local Enron report"):
        st.session_state["local_report_version"] = version
    if st.session_state.get("local_report_version") == version:
        results = load_report(version)
        st.dataframe(_metric_style(pd.DataFrame(results_table(results))), hide_index=True)
        names = list(results)
        name = st.selectbox("Local detector", names, index=names.index("word_scores_cleaned"),
                            key="local_detector")
        show_confusion_matrix(results[name]["enron_test"])


def main():
    st.set_page_config(page_title="Spam Classifier", layout="wide")
    st.title("Spam Classifier")
    st.caption("Live email classification and the team's cross-corpus experiments")
    try:
        version = file_version([ENRON_CSV])
        show_demo(*load_detectors(version))
        if not (ROOT / FILLER_PATHS["enron"]).is_file():
            st.caption(
                "No Enron filler list is available. The shared cleaned configuration "
                "removes stopwords and ignores rare words, with an empty filler list."
            )
        show_report(version)
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()


if __name__ == "__main__":
    main()
