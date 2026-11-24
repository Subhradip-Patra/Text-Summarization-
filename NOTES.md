# Project Notes

Running log of decisions, settings and results. Newest log entries at the bottom.

## Decisions
- Folder layout: `data/`, `src/`, `notebooks/`, `results/` (see README.md).
- Data and model weights are kept out of git (too large; data can be re-downloaded).
- Package versions not pinned yet; pin them after the first working Colab run.
- Two requirement files: `requirements.txt` (light, local: data, baselines,
  ROUGE) and `requirements-colab.txt` (torch, transformers etc. for GPU training).
  Reason: no need to install large GPU packages on a PC that never trains.
- **Data source: the Parquet copy of XL-Sum** on the Hugging Face branch
  `refs/convert/parquet` (not the original `.tar.bz2` files on the main branch).
  Reasons: (1) Parquet is stored in chunks of 1,000 rows, so we can download
  only the chunks we need (~28 MB instead of ~300 MB for the first sample);
  (2) `datasets` 5.x can no longer run XL-Sum's old loading script.
- **Validation and test samples = the first N examples** of each file.
  Checked: their lengths match chunks from elsewhere in the dataset.
- **Train sample = random chunks, seed 42** (`take_random_chunk_sample` in
  `src/data_utils.py`): 4 random chunks, 400 random examples from each.
  Reason: the first chunks of the train files contain unusually long articles,
  so "first N" gave a train sample unlike validation/test (see Log 2026-11-23/24).
- **The block of long articles at the start of train is skipped**
  (`SKIP_FIRST_TRAIN_CHUNKS` in `src/data_utils.py`): English chunks 0-27,
  Bengali chunks 0-1 of the first train file. Reason: those articles are
  1.5-2x longer with longer summaries (24-31 vs ~21 words). With only 1,600
  training examples, they would teach mT5 to write longer summaries than the
  test set expects. Limitation (state in report): our train sample is drawn
  from ~91% (English) / ~75% (Bengali) of the official train split, not all of it.
- **Cleaning:** strip spaces at both ends + Unicode NFC normalisation (so
  identical-looking Bengali letters are stored the same way for ROUGE). Drop
  examples with an empty article or summary. No other cleaning: XL-Sum noise
  (bylines like "Kate DaileyBBC News", link text, Bengali photo captions)
  is left as-is.

## Settings
- Languages: English, Bengali (XL-Sum v2.0, Parquet copy).
- Sample sizes per language: train 1,600 / validation 200 / test 200.
- Train sampling: 4 random chunks x 400 examples, `RANDOM_SEED = 42`.
  Chunks with fewer than 400 rows are skipped (e.g. the small last chunk of a file).
  Long-article block skipped: `SKIP_FIRST_TRAIN_CHUNKS = {"english": 28, "bengali": 2}`.
  Chunks drawn with seed 42: English 0000.parquet chunks 40, 85, 153 and
  0001.parquet chunk 7; Bengali 0000.parquet chunks 2, 4, 6, 7.
- Saved as `data/processed/{language}_{split}.jsonl` (UTF-8, one example per line;
  columns `id, url, title, text, summary`). Not in git; rebuild with
  `python -m src.data_utils`.

### Sample statistics (words = split on spaces)

| Language | Split | n | Avg article words | Avg summary words |
|---|---|---|---|---|
| English | train | 1600 | 431.3 | 21.4 |
| English | validation | 200 | 457.9 | 20.9 |
| English | test | 200 | 463.4 | 21.6 |
| Bengali | train | 1600 | 499.3 | 21.4 |
| Bengali | validation | 200 | 489.0 | 21.1 |
| Bengali | test | 200 | 514.3 | 21.6 |

No empty texts and no repeated IDs (within or across splits) in any file.

## Results
_(ROUGE tables for Lead-3, TextRank and mT5-small, English and Bengali)_

## Log
- **2026-11-23**: Project skeleton created: folders, requirements.txt, .gitignore,
  README.md, this file. Git repository initialised.
- **2026-11-23**: `src/data_utils.py` written. First version took the first N
  examples of every split. Real XL-Sum download ~28 MB (the PC's network
  counter showed 117 MB, but that includes other traffic).
  Problem found: train sample much longer than validation/test (English 658 vs
  ~460 article words, 31 vs 21 summary words; Bengali 1037 vs ~500, 29 vs 21).
- **2026-11-24**: Train sampling changed to 4 random chunks (seed 42).
  Checked the article size of every chunk from the Parquet metadata: the
  **train split itself starts with a block of long articles** — English chunks
  0-27 (~9% of train), Bengali chunks 0-1 (~25% of train). All other chunks,
  and all of validation/test, are alike. The seed-42 draw picked English chunks
  12, 57, 125, 140 (one long) and Bengali chunks 0, 1, 2, 5 (two long), which is
  why train is still longer than validation/test, especially for Bengali.
  (That draw gave train averages of English 492.6 / 23.9 and Bengali
  718.3 / 24.7 article / summary words.)
- **2026-11-24**: Decided to skip the long block when sampling train
  (options considered: skip it; spread the sample over every chunk; keep as is).
  Rebuilt train: now matches validation/test (English 431 / 21.4, Bengali
  499 / 21.4 article / summary words). Validation and test unchanged.
- **2026-11-24: network problem, train download done with IPv4 forced.**
  Python requests to Hugging Face hung forever: this network's IPv6 route to
  huggingface.co was broken (IPv6 connections timed out, IPv4 connected in
  0.05 s). `curl` worked because it falls back to IPv4 automatically; Python
  did not. Fix used: a one-off helper script that makes Python use IPv4 only
  and then runs `src.data_utils` unchanged.
  **Why the helper is outside the project:** it fixes a problem with this
  network on this day, not with the project. Keeping it out means the project
  code has no network tricks in it, works unchanged on Colab/Kaggle and other
  networks, and the samples are saved to disk, so the download is not needed
  again. If it happens again: try another network, or set Windows to "prefer
  IPv4 over IPv6".
