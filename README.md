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

## Run

```bash
uv run python -m spam_classifier.run_experiments [--all-variants]
uv run python -m spam_classifier.run_analysis
uv run python -m spam_classifier.run_plots
```

**`run_experiments`** runs six training scenarios: `enron`, `spamassassin`, `ling`,
`enron_spamassassin`, `enron_ling` and `spamassassin_ling`. Each runs for 5 seeds
on body text only. Every corpus is split 80/20, stratified by label. A corpus used for
training is tested on its 20% split; any other corpus is tested in full. It writes:

- `docs/experiment_results/raw/results_<scenario>.csv`: one row per seed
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

SC-7 tests (small fixtures; no raw CSV or SpamAssassin download required):

```bash
uv run python -m unittest discover -s tests -p test_app.py
```

The full suite still has two pre-existing errors in `test_naive_bayes_filter`
because SC-8 is a scaffold raising `NotImplementedError`. SC-7 never invokes it.
