# AIO2027 Spam Classifier

## Setup

Install Python 3.12+ and [uv](https://docs.astral.sh/uv/getting-started/installation/),
then run these commands from the repository root:

```bash
uv sync
uv run python -m nltk.downloader stopwords
```

## Data

The experiments use three corpora:

| Corpus | Source | Where it goes |
| --- | --- | --- |
| Enron-Spam | [enron_spam_data.zip](https://github.com/MWiechmann/enron_spam_data/blob/master/enron_spam_data.zip) | `data/raw/enron_spam_data.csv` |
| Ling-Spam | [Ling-Spam Dataset on Kaggle](https://www.kaggle.com/datasets/mandygu/lingspam-dataset) (`messages.csv`) | `data/raw/messages.csv` |
| SpamAssassin | Hugging Face dataset `talby/spamassassin` | downloaded automatically on first run |

Download the Enron and Ling-Spam files yourself. They are not in the repository:
git ignores everything in `data/raw/` except its `.gitignore`. For Ling-Spam, sign in
to Kaggle, download the dataset, unzip it, and put `messages.csv` (columns `subject`,
`message`, `label`) in `data/raw/`. Duplicate emails are
removed when each corpus is loaded.

**The Streamlit demo needs only the local Enron CSV and NLTK stopwords.** It does
not download SpamAssassin or require Ling-Spam. A missing Enron CSV displays setup
instructions and stops the app.

## Streamlit demo

```bash
uv run streamlit run app.py
```

If an existing Windows console launcher reports `uv trampoline failed to canonicalize
script path`, use `uv run python -m streamlit run app.py`. This module entry point
was verified on the current machine; its installed `streamlit` launcher has that error.

Open the local URL printed by Streamlit (normally `http://localhost:8501`).
Enter a subject and body, then click **Classify email**. The app shows the cleaned
Word-score and Naive Bayes verdicts, confidence percentages and the email's top
five spam-scored words. Empty inputs are allowed; the word-score detector returns
**Not spam** when it recognizes no words. Confidence is the spam score for a spam
verdict and `1 - score` otherwise; it is not a calibrated guarantee. Naive Bayes
uses `spam_probability()`, rather than its unbounded log-odds prediction margin.

Training uses `load_emails_from_enron(with_subject=False)`, body-only deduplication,
and `split_emails(seed=SEEDS[0])` (currently seed 1, stratified 80/20), matching the
current CLI's first Enron scenario. Both pasted fields are scored for the demo.
`build_filters(all_variants=True)[0]` supplies the existing cleaned models; the app
does not change model, preprocessing, splitting or evaluation code. If the Enron
filler-list CSV is absent, the shared configuration uses an empty filler list;
stopword and rare-word filtering still apply. The app displays this condition.

The report on the same page includes:

- Statistics and frequent cleaned training words from the local Enron split.
- The team's saved five-seed summaries for all six training scenarios, read directly
  from `docs/experiment_results/summary/summary_*.csv`, with a CSV download.
- A selectable scenario, seed, detector and test set for the confusion matrix and
  exact per-seed results from `docs/experiment_results/raw/results_*.csv`.
- All eight PNG charts from `docs/experiment_results/figures/`, without regenerating
  or modifying the team's artifacts.
- **Run local Enron report**: an optional cached run of all eight current variants
  on the same local split as the demo. Its table comes directly from
  `results_table(run_experiments(..., scenario="enron", save_vocab=False))`.
  It writes no vocabularies and uses separate filters so the demo stays unchanged.

The saved research compares the three core keep-all models across seeds 1–5;
the live demo uses two cleaned models on one seed. Summary columns contain means
and sample standard deviations. Confusion matrices use integer counts from a
selected seed, not averaged counts. The committed CSV/PNG exports were added in
`38e40bb`; `docs/Spam Filter Experiment Charts.html` embeds an older 2026-12-04
run, so the app uses the CSV/PNG exports. Saved snapshots may differ from local
retraining after code or data updates; they are labelled separately in the app.

Example emails:

| Input | Subject | Body | Expected verdict |
| --- | --- | --- | --- |
| Spam | WIN FREE MONEY NOW | Congratulations! Claim your free cash prize. Click here for this limited offer. | Both: Spam |
| Normal | Project meeting tomorrow | Please review the attached budget report before our team meeting. Let us discuss the project schedule tomorrow. | Both: Not spam |
| Empty | (leave blank) | (leave blank) | Word score: Not spam; Bayes uses its class prior |

## Startup measurements

Measured on Windows with Python 3.13.7 and Streamlit 1.67.0 on 2026-12-08,
using the full 51,656,345-byte Enron CSV. Body-only deduplication gives **29,781**
emails: **23,825 train** and **5,956 test**. Streamlit `AppTest` in a fresh Python
process took **11.5 seconds** to render the demo and saved report. Subsequent email
submissions took **0.69–0.77 seconds**. Running the optional eight-variant local
report took another **39.7 seconds**; a rerun with that report cached took
**0.77 seconds**. Timings include imports, loading, splitting, fitting and rendering,
but exclude package/corpus installation and browser/server startup.

The spam example returned Word score **76.1%**, Bayes **100.0%**; the normal example
returned **73.5%**, **100.0%**; the empty example returned **100.0%**, **53.0%**.
Percentages are confidence in the predicted class, rounded to one decimal place.

The split and fitted detectors use `st.cache_resource`; local experiment results
and saved CSV reads use `st.cache_data`. The expensive local experiment is opt-in.
CSV edits invalidate their corresponding caches using file size and modification
time. Restart the server after changing model/preprocessing code or filler lists,
which the shared modules load at import time. Open the page before presenting and
leave the server running; restarting clears in-memory caches.

Reproduce the timings in a fresh process from the repository root:

```bash
uv run python -c "from time import perf_counter; start = perf_counter(); from streamlit.testing.v1 import AppTest; app = AppTest.from_file('app.py', default_timeout=240).run(); assert not app.exception; print('Cold seconds:', perf_counter() - start); start = perf_counter(); app.button[1].click().run(); assert not app.exception; print('Local report seconds:', perf_counter() - start); start = perf_counter(); app.run(); assert not app.exception; print('Cached seconds:', perf_counter() - start)"
```

## Run experiments

```bash
uv run python -m spam_classifier.run_experiments
# Include all preprocessing variants when needed:
uv run python -m spam_classifier.run_experiments --all-variants
uv run python -m spam_classifier.run_analysis
uv run python -m spam_classifier.run_plots
```

**`run_experiments`** runs six training scenarios: `enron`, `spamassassin`, `ling`,
`enron_spamassassin`, `enron_ling` and `spamassassin_ling`. Each runs for 5 seeds
on body text only. Every corpus is split 80/20, stratified by label. A corpus used for
training is tested on its 20% split; any other corpus is tested in full. It writes:

- `docs/experiment_results/raw/results_<scenario>.csv`: one row per detector/test set/seed
- `docs/experiment_results/summary/summary_<scenario>.csv`: mean and std over seeds

By default it runs `always_not_spam`, `word_scores` and `naive_bayes_keep_all`, which
use the same keep-all preprocessing so that only the model differs. `--all-variants`
adds the preprocessing variants `no_stopwords`, `no_filler_words`, `no_rare_words`,
`word_scores_cleaned` and `naive_bayes_cleaned`. Only this mode saves the
`no_stopwords` vocabulary (`docs/<scenario>_no_stopwords_vocab.csv`, git-ignored)
that `run_analysis` needs.

**`run_analysis`** reads those vocabularies and writes one filler-word list per scenario
to `docs/filler_list_<scenario>_train.csv` (the `spamassassin` file is spelled
`filler_list_spamassasin_train.csv`). A filler word is frequent and its score is
close to the average. If a list is missing, the filler-word variants remove no filler
words.

**`run_plots`** reads the summaries and writes:

- FPR and F1 heatmaps (`*_heatmap_*.png`) and pooled-vs-single bar charts
  (`pooled_*.png`) to `docs/experiment_results/figures/`
- `docs/experiment_results/summary/pooled_unseen.csv`: results on the corpus each
  pooled scenario left out of training

## Test

```bash
uv run python -m unittest discover -s tests
```

SC-7 tests use small email fixtures and the committed experiment artifacts; they
require neither raw training CSVs nor a SpamAssassin download:

```bash
uv run python -m unittest discover -s tests -p test_app.py
```
