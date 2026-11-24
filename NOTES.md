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

### Evaluation settings
- ROUGE-1, ROUGE-2, ROUGE-L, ROUGE-Lsum; F1 x 100, averaged over the 200 test examples.
- `rouge-score` 0.1.2 with our tokenizer (`src/text_utils.py`), **no stemming**,
  both reference and prediction split one sentence per line (for ROUGE-Lsum).
- Baselines: Lead-1, Lead-3 (first 1 / 3 sentences), TextRank (top 3 sentences).

## Glossary
- **TF-IDF**: a score for each word in a sentence. High if the word appears in this
  sentence but in few other sentences ("Uighur"), low for words that are everywhere ("the").
- **Cosine similarity**: compares two TF-IDF lists of numbers; 1 = same important words,
  0 = no words in common. Used by TextRank to say how alike two sentences are.
- **PageRank**: Google's method for ranking web pages, used on sentences. A sentence
  gets a high score if it is similar to many other high-scoring sentences ("central").
- **Precision**: of the words in OUR summary, what share also appear in the reference.
  Long summaries have low precision (many extra words).
- **Recall**: of the words in the REFERENCE, what share our summary found.
  Long summaries have high recall (more chances to hit).
- **F1**: one number combining precision and recall (their harmonic mean). It is only high
  when BOTH are high, so it is fair to short and long summaries. We report F1.

## Results

### Baselines, test split (200 examples per language), ROUGE F1 x 100

| Language | Method | R-1 | R-2 | R-L | R-Lsum |
|---|---|---|---|---|---|
| English | Lead-1 | 16.14 | 1.12 | 11.41 | 11.45 |
| English | Lead-3 | 19.18 | 2.48 | 12.27 | 14.73 |
| English | TextRank | 16.81 | 3.18 | 11.36 | 13.09 |
| Bengali | Lead-1 | 15.39 | 5.79 | 13.25 | 13.28 |
| Bengali | Lead-3 | 15.43 | 4.67 | 11.53 | 13.34 |
| Bengali | TextRank | 12.71 | 3.51 | 9.66 | 11.13 |

"Chance level" (each reference scored against an unrelated reference): R-1 = 11.99 (EN), 2.25 (BN).
Full table: `results/scores/rouge_scores.csv`.

## Limitations (for the final report)
- **XL-Sum removed the summary sentence from the article** (it was the BBC's bold intro), so
  Lead-1/Lead-3 really start at the article's 2nd sentence, often a byline or photo caption.
  This is why Lead baselines are weak on XL-Sum compared with CNN/DailyMail.
- **No stemming** (rouge-score's stemmer is English-only). English R-1 with stemming would be
  ~1.2 points higher (Lead-3: 20.36 vs 19.18), so our English scores are slightly below papers'.
- **Do not compare R-1 across languages directly**: English chance-level R-1 is 12.0 (shared
  words like "the", "a") vs 2.3 for Bengali. Compare methods within a language.
- **Length mismatch**: references are ~1 sentence (~21 words); Lead-3 is 50-58 words and
  TextRank 64-89 words. TextRank favours long sentences.
- Bengali sentence splitting is a simple rule (`।?!`), not a trained model; captions without
  punctuation get glued to the next sentence.
- Only 200 test examples per language: small differences (< ~1 point) may be noise.
- Train sample drawn from ~91% (EN) / ~75% (BN) of the train split (see Decisions).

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
- **2026-11-24: Text helpers (`src/text_utils.py`).**
  Decision: own word tokenizer (keep Unicode letters, marks, digits; lowercase; NFC) + sentence splitter (NLTK `punkt_tab` for English, split after `।?!` for Bengali).
  Why: default ROUGE tokenizer gave Bengali **0 words**; regex `\w` (also sklearn's TF-IDF default) cuts Bengali words at vowel signs (মুসলিমকে -> ম, সল, মক); NLTK doesn't know `।`.
  Alternatives: regex `\w+` (breaks words), splitting on spaces only (keeps punctuation glued to words), regex rule for English too (splits at "Mr.", "U.S.").
  Result: tokens/space-words on test = 1.02 (EN), 1.01 (BN); avg sentences/article 21.9 (EN, 21.2 words each), 34.9 (BN, 14.7 words each). `punkt_tab` download worked directly (no IPv4 helper needed).
- **2026-11-24: Baselines (`src/baselines.py`): Lead-1, Lead-3, TextRank on the 200 test examples.**
  Decision: TextRank = TF-IDF (our tokenizer) + cosine similarity + PageRank (networkx), top 3 sentences in article order; Lead-1 added because references are 1 sentence.
  Why: standard, explainable baselines; Lead-1 matches reference length (~21 words), Lead-3/TextRank are 3x longer.
  Alternatives: TextRank with word-overlap similarity (original paper) — TF-IDF chosen as it down-weights common words; summary length in words instead of sentences (kept sentences, simpler).
  Result: avg words EN Lead-1 22.6 / Lead-3 58.3 / TextRank 89.4; BN 18.7 / 49.8 / 63.6. TextRank prefers long sentences (they share more words).
- **2026-11-24: ROUGE evaluation (`src/evaluate.py`).**
  Decision: `rouge-score` + our tokenizer, no stemming, F1 x 100; both texts split one sentence per line inside `score()`, so baselines and mT5 are treated identically.
  Why: default tokenizer scores Lead-3 Bengali R-1 = **0.00** (ours 15.43); for English ours gives exactly the default result (19.18), so nothing changes there.
  Alternatives: `rouge-score` default (Bengali = 0); XL-Sum authors' multilingual ROUGE fork (extra install, harder to explain); stemming for English only (languages scored differently).
  Result: table in Results; output in `results/scores/rouge_scores.csv`.
- **2026-11-24: Sanity checks of the scores.**
  Decision: accept the baseline scores as correct.
  Why: text vs itself = 100 for all 4 measures (EN and BN); unrelated summaries = low but non-zero (R-1 12.0 EN, 2.3 BN); Bengali in the same range as English; samples inspected by eye.
  Alternatives: n/a (checks only).
  Result: Lead baselines weak because XL-Sum removed the intro sentence from articles; this and other limitations are in "Limitations (for the final report)".
- **2026-11-24: Glossary and limitations sections added to this file.**
  Decision: plain-language glossary (TF-IDF, cosine similarity, PageRank, precision, recall, F1) and a "Limitations (for the final report)" list.
  Why: every term must be explainable to examiners; limitations collected in one place for the report.
  Alternatives: keep explanations only in code comments (harder to find when writing the report).
  Result: both sections above Results / below Settings.
