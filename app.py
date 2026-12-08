"""Run with: uv run streamlit run app.py."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from spam_classifier.dataset import Email, load_emails_from_enron, split_emails
from spam_classifier.evaluation.report import (
    dataset_stats, plot_confusion_matrix, results_table, top_words,
)
from spam_classifier.run_experiments import build_filters, run_experiments


@st.cache_resource(show_spinner="Loading and splitting the email CSV…")
def load_data() -> tuple[list[Email], list[Email]]:
    """Share the unchanged train/test emails between the demo and report."""
    return split_emails(load_emails_from_enron())


@st.cache_resource(show_spinner="Training the demo detectors…")
def load_detectors() -> tuple:
    """Fit cleaned detectors on exactly the Enron experiment training split.

    Return only the word-score detector until SC-8 adds naive_bayes_cleaned
    to build_filters. The unfinished Bayes implementation is never called.
    """
    train_emails, _ = load_data()
    filters_enron, _, _ = build_filters()
    detectors = [filters_enron["word_scores_cleaned"]]
    if "naive_bayes_cleaned" in filters_enron:
        detectors.append(filters_enron["naive_bayes_cleaned"])
    for detector in detectors:
        detector.fit(train_emails)
    return tuple(detectors)


def show_demo(word_filter, bayes_filter=None):
    """Classify a pasted email and display confidence in the predicted class."""
    st.header("Try an email")
    if bayes_filter is None:
        st.caption("Word-score detector (cleaned). Naive Bayes is pending SC-8.")
    with st.form("email_demo"):
        subject = st.text_input("Subject")
        body = st.text_area("Body", height=200)
        submitted = st.form_submit_button("Classify email")
    if submitted:
        # Keep the result visible when a report selector causes a rerun.
        st.session_state["demo_email"] = Email(subject=subject, message=body)
    email = st.session_state.get("demo_email")
    if email is None:
        return

    detectors = [("Word score (cleaned)", word_filter, word_filter.score)]
    if bayes_filter is not None:
        detectors.append(("Naive Bayes (cleaned)", bayes_filter, bayes_filter.spam_probability))
    for name, detector, score in detectors:
        prediction = detector.predict(email)
        # WordScoreFilter returns (verdict, margin), not a probability.
        is_spam = prediction[0] if isinstance(prediction, tuple) else prediction
        spam_score = score(email)
        confidence = spam_score if is_spam else 1.0 - spam_score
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


@st.cache_data(show_spinner="Running the experiment report…")
def load_report() -> dict:
    """Cache the same Enron experiment metrics printed by the CLI."""
    train_emails, test_emails = load_data()
    # Separate instances prevent report fitting from mutating cached demo filters.
    filters_enron, _, _ = build_filters()
    results = run_experiments(
        filters_enron, train_emails, {"enron_test": test_emails}, export_dir=None,
    )
    word_filter = filters_enron["word_scores_cleaned"]
    return {
        "stats": {
            "Full (deduplicated)": dataset_stats(train_emails + test_emails),
            "Train": dataset_stats(train_emails),
            "Test": dataset_stats(test_emails),
        },
        "spam_words": top_words(word_filter.spam_counts),
        "normal_words": top_words(word_filter.normal_counts),
        "results": results,
    }


def show_report():
    """Show dataset statistics, training words and held-out experiment results."""
    st.header("Experiment report")
    st.caption(
        "Enron CSV · deduplicated · stratified 80/20 split · seed 42. "
        "Matches the Enron test rows of the CLI's Enron training scenario."
    )
    report = load_report()
    st.subheader("Dataset statistics")
    st.dataframe(pd.DataFrame.from_dict(report["stats"], orient="index"))
    st.subheader("Most frequent training words (cleaned)")
    for column, label, key in zip(st.columns(2), ("Spam", "Not spam"),
                                  ("spam_words", "normal_words")):
        with column:
            st.write(label)
            st.dataframe(pd.DataFrame(report[key], columns=["Word", "Count"]),
                         hide_index=True)
    st.subheader("Results on held-out emails")
    results = report["results"]
    st.dataframe(pd.DataFrame(results_table(results)), hide_index=True)
    st.subheader("Confusion matrix")
    names = list(results)
    name = st.selectbox("Detector", names, index=names.index("word_scores_cleaned"))
    fig = plot_confusion_matrix(results[name]["enron_test"])
    try:
        st.pyplot(fig)
    finally:
        plt.close(fig)


def main():
    st.set_page_config(page_title="Spam Classifier", layout="wide")
    st.title("Spam Classifier")
    try:
        show_demo(*load_detectors())
        show_report()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()


if __name__ == "__main__":
    main()
