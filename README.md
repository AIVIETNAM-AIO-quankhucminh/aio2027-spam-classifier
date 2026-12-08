# AIO2027 Spam Classifier

## Setup

Install Python 3.12+ and [uv](https://docs.astral.sh/uv/getting-started/installation/),
then run these commands from the repository root:

```bash
uv sync
uv run python -m nltk.downloader stopwords
```

## Data

Download the
[Enron-Spam CSV](https://github.com/MWiechmann/enron_spam_data/blob/master/enron_spam_data.zip)
and extract the ZIP so the CSV is at `data/raw/enron_spam_data.csv`.
Git ignores `data/raw/`; do not commit the dataset.
The experiments and the Streamlit demo both read this file.

## Run

```bash
uv run streamlit run app.py
uv run python -m spam_classifier.run_experiments
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).
Enter a subject and body, then click **Classify email**. Empty inputs are allowed.
The word-score detector returns **Not spam** when it recognizes no words.
Confidence is the spam score for a spam verdict and `1 - score` otherwise,
displayed as a percentage. It is a model score, not a calibrated probability.

The same page shows dataset statistics, frequent training words, all six
experiment rows and a selectable confusion matrix. Both entry points use the
same CSV loader, deduplication, stratified 80/20 split (seed 42), Enron filler
list, filters and evaluation code. The report matches the Enron test rows of
the CLI's first training scenario. The CLI also downloads SpamAssassin and
runs all three training scenarios.
The demo needs only the local Enron CSV and the NLTK stopwords corpus.

SC-8 is not implemented on this branch, so SC-7 uses the allowed single-detector
scope: `load_detectors()` returns `(word_filter,)`. Once SC-8 registers
`naive_bayes_cleaned` in the Enron dictionary from `build_filters()`, the app
will load it and show its verdict, confidence and report row too.

Example emails:

| Input | Subject | Body | Expected verdict |
| --- | --- | --- | --- |
| Spam | WIN FREE MONEY NOW | Congratulations! Claim your free cash prize. Click here for this limited offer. | Spam |
| Normal | Project meeting tomorrow | Please review the attached budget report before our team meeting. Let us discuss the project schedule tomorrow. | Not spam |
| Empty | (leave blank) | (leave blank) | Not spam |

## Startup measurements

Measured on Windows with Python 3.13.7 and Streamlit 1.67.0 on 2026-12-05,
using the full 51,656,345-byte CSV: 30,494 deduplicated emails, 24,395 training
and 6,099 test emails. Two fresh Python processes took **47.5–49.3 seconds**
to render the full app and report through Streamlit's `AppTest`.
This includes Python imports, CSV loading, splitting, fitting and all six
experiments; it excludes package/corpus installation and browser/server startup.
Cached email submissions took **0.40–0.44 seconds**. The examples above gave
Spam (74.3%), Not spam (78.2%) and Not spam (100.0%), respectively.

Filters and the shared split use `st.cache_resource`; report results use
`st.cache_data`. Open the page once before presenting and leave the server
running. Widget changes and further sessions reuse the fitted filters and
results. Restarting the server clears the in-memory caches; restart after
replacing the CSV or training configuration.

Reproduce the timing in a fresh process from the repository root:

```bash
uv run python -c "from time import perf_counter; start = perf_counter(); from streamlit.testing.v1 import AppTest; app = AppTest.from_file('app.py', default_timeout=180).run(); assert not app.exception; print('Cold seconds:', perf_counter() - start); start = perf_counter(); app.run(); assert not app.exception; print('Cached seconds:', perf_counter() - start)"
```

## Test

```bash
uv run python -m unittest discover -s tests
```

SC-7 tests (small fixtures; no raw CSV or SpamAssassin download required):

```bash
uv run python -m unittest discover -s tests -p test_app.py
```

The full suite still has two pre-existing errors in `test_naive_bayes_filter`
because SC-8 is a scaffold raising `NotImplementedError`. SC-7 never invokes it.
