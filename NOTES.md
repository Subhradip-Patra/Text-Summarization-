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

### mT5 training settings (`src/train_mt5.py`, run in `notebooks/03_finetune_mt5_colab.ipynb`)
**One model for both languages:** the 1,600 English + 1,600 Bengali train examples are
mixed into one training set of 3,200; validation = 200 + 200 = 400 examples.

| Setting | Value | In simple words |
|---|---|---|
| Model | `google/mt5-small` | Google's multilingual T5, small size (300M parameters), pre-trained on 101 languages including Bengali. Small enough for a free Colab T4 GPU. |
| Max article length | 512 tokens | Longer articles are cut at the end. News puts the key facts first. The XL-Sum paper also used 512. Cuts 54% of English and 95% of Bengali train articles (see Limitations). |
| Max summary length | 128 tokens | Longest summary the model learns and writes. mT5 needs ~1.6 tokens per English word and ~2.6 per Bengali word, so the ~21-word summaries are ~33 (EN) / ~56 (BN) tokens; the longest is 106 (BN). 128 cuts none (64, our first idea, would have cut 33% of Bengali summaries). |
| Learning rate | 5e-4 (0.0005) | How big a correction the model makes after each batch. Too big = unstable, too small = learns very slowly. 5e-4 is common for mT5-small. |
| Warm-up | 200 steps, then linear decay | The learning rate starts at 0, rises to 5e-4 over the first 200 steps (~5% of training), then falls slowly to 0 by the end. Avoids big, damaging steps at the start. |
| Batch size | 8 | The model reads 8 examples, then makes one correction (one "step"). 3,200 / 8 = 400 steps per epoch. |
| Epochs | 10 (≈ 4,000 steps) | One epoch = the model has seen every training example once. Small data needs several passes. |
| Optimizer | AdamW | The rule for how weights are corrected; the standard choice. It keeps 2 running averages per weight, which is why a checkpoint is ~3.6 GB (1.2 GB model + 2.4 GB optimizer). |
| Weight decay | 0.01 | Gently pulls weights towards zero, a mild protection against memorising the training data. |
| Precision | fp32 (no fp16 / bf16) | Numbers stored with full precision. mT5 is known to produce `nan` (broken) loss in fp16, and the T4 does not support bf16. Slower, but safe. |
| Checking progress | validation loss after every epoch | Measures the loss on the 400 validation examples the model never trains on. |
| Best model | epoch with the lowest validation loss | `load_best_model_at_end`: if later epochs get worse (overfitting), we go back to the best one. The test set is not used to choose. |
| Checkpoints | every epoch, to Google Drive, keep 2 | Saved to `MyDrive/text-summarization/checkpoints/mt5small-run1/`; only the best and the newest are kept (~7 GB). Resume with `trainer.train(resume_from_checkpoint=...)`. |
| Seed | 42 | Fixes the random choices (shuffling, dropout) so a run can be repeated. Same seed as data sampling. |
| Beam search | 4 beams | When writing a summary, keep the 4 most likely partial summaries at each step and pick the best complete one. Better than always taking the single most likely next token. |
| No repeat n-gram | 3 | The model may not repeat the same 3 tokens in a row, which stops "the the the..." style loops. |
| Length penalty | 1.5 | Beam search compares finished summaries by score ÷ length^1.5, so values above 1.0 favour longer summaries. Chosen on validation (Log 2026-12-06), not on test. |
| Method name | `mt5small` | Summaries saved as `results/summaries/mt5small_{language}_test.jsonl` (same columns as the baselines), so `src/evaluate.py` scores them in the same way. |

## Glossary
- **TF-IDF**: a score for each word in a sentence. High if the word appears in this
  sentence but in few other sentences ("Uighur"), low for words that are everywhere ("the").
- **Cosine similarity**: compares two TF-IDF lists of numbers; 1 = same important words,
  0 = no words in common. Used by TextRank to say how alike two sentences are.
- **Token**: the unit mT5 reads and writes: a whole word or a piece of one ("summar" + "ization").
  Rare words, and many Bengali words, are split into several tokens.
- **Fine-tuning**: taking a model that was already trained on lots of general text
  (pre-training) and training it a little more on our task (article -> summary).
- **Loss**: a number that says how wrong the model's predictions are on some examples
  (lower = better). Training = changing the weights step by step to make the loss smaller.
- **Training / validation loss**: loss on the examples the model learns from / on examples it
  never learns from. If training loss keeps falling but validation loss rises, the model is
  **overfitting** (memorising the training examples instead of learning to summarise).
- **Step, batch, epoch**: a batch is a group of 8 examples; after each batch the model makes
  one correction (a step); an epoch is one full pass over all training examples.
- **Checkpoint**: a saved snapshot of training (model weights, optimizer state, step number)
  so training can continue from there after an interruption.
- **Beam search**: a way of writing text that keeps several candidate continuations at
  once and picks the best complete one at the end.
- **PageRank**: Google's method for ranking web pages, used on sentences. A sentence
  gets a high score if it is similar to many other high-scoring sentences ("central").
- **Precision**: of the words in OUR summary, what share also appear in the reference.
  Long summaries have low precision (many extra words).
- **Recall**: of the words in the REFERENCE, what share our summary found.
  Long summaries have high recall (more chances to hit).
- **F1**: one number combining precision and recall (their harmonic mean). It is only high
  when BOTH are high, so it is fair to short and long summaries. We report F1.
- **Bootstrap test (paired)**: a way to check if one method beating another could be luck.
  For each test article we take (mT5 score − Lead-3 score). Then we build 1,000 new "test sets"
  by drawing 200 articles at random from our 200, with replacement (some twice, some not at all),
  and compute the average difference on each. The middle 95% of these 1,000 averages is the
  **95% confidence interval**. The **p-value** is how often a difference as big as ours appears
  when we pretend the two methods are equally good; below 0.05 = "significant" (unlikely to be luck).
  Code and full explanation: `src/significance.py`.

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

### All methods incl. mT5-small, test split (200 examples per language), ROUGE F1 x 100

| Language | Method | R-1 | R-2 | R-L | R-Lsum |
|---|---|---|---|---|---|
| English | Lead-1 | 16.14 | 1.12 | 11.41 | 11.45 |
| English | Lead-3 | 19.18 | 2.48 | 12.27 | 14.73 |
| English | TextRank | 16.81 | 3.18 | 11.36 | 13.09 |
| English | **mT5-small** | **26.84** | **6.89** | **19.96** | **20.08** |
| Bengali | Lead-1 | 15.39 | 5.79 | 13.25 | 13.28 |
| Bengali | Lead-3 | 15.43 | 4.67 | 11.53 | 13.34 |
| Bengali | TextRank | 12.71 | 3.51 | 9.66 | 11.13 |
| Bengali | **mT5-small** | **16.65** | **5.85** | **14.05** | **14.27** |

mT5-small: one model for both languages, best epoch 4 (checkpoint-1600), beam 4, length penalty 1.5.
Test output checks (`check_predictions`): 0 empty, 0 with `<extra_id..>`, 0 Bengali summaries
without Bengali letters; average words EN 23.0 (reference 21.6), BN 16.0 (reference 21.6).

### Is mT5 better than Lead-3? Paired bootstrap test (1,000 resamples, seed 42)
Difference = mT5-small − Lead-3, in ROUGE F1 points (`results/scores/significance.csv`, `src/significance.py`).

| Language | ROUGE | Mean diff | 95% CI | p-value |
|---|---|---|---|---|
| English | R-1 | +7.66 | [6.30, 9.09] | 0.001 |
| English | R-2 | +4.40 | [3.38, 5.45] | 0.001 |
| English | R-L | +7.69 | [6.63, 8.88] | 0.001 |
| English | R-Lsum | +5.35 | [4.14, 6.57] | 0.001 |
| Bengali | R-1 | +1.22 | [−0.35, 2.79] | 0.133 |
| Bengali | R-2 | +1.17 | [−0.03, 2.26] | 0.046 |
| Bengali | R-L | +2.51 | [1.08, 3.88] | 0.001 |
| Bengali | R-Lsum | +0.94 | [−0.49, 2.32] | 0.229 |

p = 0.001 is the smallest possible value with 1,000 resamples (none of them came close).
**English: mT5 is clearly better on all four measures.** **Bengali: only R-L is clearly better**;
R-1 and R-Lsum are not significant (the interval includes 0), and R-2 is borderline
(p just under 0.05, but the interval just touches 0). So for Bengali we cannot claim
mT5 beats Lead-3 overall with 200 test articles.

### Human evaluation: mT5-small vs Lead-3 (blind, 20 test articles per language, 3 raters)
Average score, 1 = poor, 3 = good (`results/scores/human_eval.csv`, `src/human_eval.py`).
Each average is over 20 articles x 3 raters = 60 ratings. Agreement: Fleiss' kappa (3 raters),
computed on all 40 rated summaries per language.

| Language | Criterion | mT5-small | Lead-3 | Fleiss' kappa |
|---|---|---|---|---|
| English | faithfulness | 1.10 | 3.00 | 0.86 |
| English | fluency | 2.15 | 2.88 | 0.28 |
| English | main point | 1.17 | 2.80 | 0.60 |
| Bengali | faithfulness | 1.60 | 2.98 | 0.73 |
| Bengali | fluency | 2.28 | 2.67 | 0.22 |
| Bengali | main point | 1.65 | 2.78 | 0.51 |

mT5 faithfulness = 1 from at least 2 of 3 raters: **English 19/20 items** (all but item 14),
**Bengali 12/20** (items 2, 4, 5, 6, 7, 8, 10, 13, 15, 17, 18, 20). Lead-3: 0/20 in both languages.
Raters agree strongly on faithfulness (0.73-0.86) and moderately on main point (0.51-0.60), but
only fairly on fluency (0.22-0.28), so the fluency averages are the least reliable.
So although mT5 wins on ROUGE (clearly for English), people judge most of its summaries to
contain invented or wrong facts; Lead-3 copies the article and cannot invent facts (see Log).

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
- **mT5 sees only the start of most articles**: input is cut at 512 tokens. Bengali articles have a
  median of 1,270 tokens (mT5 splits Bengali into more pieces), so the model usually reads only about
  the first 40% of a Bengali article, vs ~90% of an English one. Same limit as the XL-Sum paper.
- **mT5 invents facts (hallucination)**: summaries read fluently but can contain names and
  details that are not in the article, e.g. invented or garbled person names. ROUGE does not
  catch this; a fluent summary with a wrong name can still score well. The human evaluation
  confirms it is common: at least 2 of 3 raters gave mT5 faithfulness 1 in 19/20 English and
  12/20 Bengali items (see Results).
- **Bangladesh bias in Bengali outputs**: the model adds "Bangladesh" where it does not belong.
  In 9 of 200 Bengali test summaries the word বাংলাদেশ appears although it is nowhere in the
  article, e.g. "বাংলাদেশের আমাজনের প্রতিষ্ঠাতা জেফ বেজোস" ("Bangladesh's Amazon founder Jeff
  Bezos") and "বাংলাদেশের জার্মান দার্শনিক ... হেরম্যান এবিংহউস" ("Bangladesh's German philosopher
  Hermann Ebbinghaus"). Likely cause: many BBC Bangla training articles are about Bangladesh.
- **Some XL-Sum references are teasers, not summaries**: e.g. "রুশ, আরবী কিংবা ম্যান্ডারিন ভাষা
  জানতে চান? ..." ("Want to learn Russian, Arabic or Mandarin? ..."). Such an intro does not state
  the article's facts, so no summariser (and no extractive baseline) can match it; this lowers
  every method's scores.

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
- **2026-11-27: GitHub set up; author email made private.**
  Decision: repo pushed to https://github.com/Subhradip-Patra/Text-Summarization- (public). This repository's git email set to the GitHub no-reply address, and the 4 existing commits rewritten (`git filter-branch`) to use it before the first push.
  Why: Colab gets the code with `git clone`; a public repo needs no access token. The no-reply address keeps the personal email out of the public history.
  Alternatives: private repo (needs a token in Colab Secrets); uploading files to Drive by hand (easy to get out of sync).
  Result: commit contents and dates unchanged (same file tree before/after); only the email changed, so the commit IDs changed.
- **2026-11-27: Week 2 training code: `src/train_mt5.py` + notebook 03 (not yet run on a GPU).**
  Decision: one mT5-small model for English + Bengali mixed; Hugging Face `Seq2SeqTrainer`; fp32; AdamW; checkpoints to Google Drive every epoch; best epoch picked by validation loss; data rebuilt on Colab with `python -m src.data_utils` and checked against the statistics table above.
  Why: one model = half the GPU time and space, matches the multilingual aim; the Trainer gives training, checkpointing and resuming without our own loop; fp16 is known to break mT5; Drive survives Colab disconnects.
  Alternatives: two separate models (one per language); own PyTorch training loop (more code to explain); Adafactor optimizer (smaller checkpoints, not needed: Drive has plenty of space); choosing the best epoch by validation ROUGE (needs slow generation every epoch).
  Result: first full run on 2026-12-06: 53 min on a T4, best epoch 4 (validation loss 2.768); see Log 2026-12-06 and Results.
- **2026-11-27: CPU check of the training code (tiny random model, not real training).**
  Decision: before using Colab GPU time, ran `src/train_mt5.py` end to end on the PC with a tiny random mT5 (real mT5 tokenizer, 16-dim layers) in a throwaway environment outside the project (torch 2.15 CPU, transformers 5.24.1): tokenize -> train 10 steps -> save -> resume from checkpoint-10 to step 20 -> best model -> generate -> save summaries -> sanity checks.
  Why: catches code/version errors on the PC instead of on Colab.
  Alternatives: go straight to Colab (smoke test there costs GPU time per bug).
  Result: everything ran. Two findings: (1) Bengali summaries are up to 106 tokens -> `MAX_SUMMARY_TOKENS` raised from 64 to 128. (2) transformers 5.x marks mT5 as "tied" (output layer `lm_head` = input embeddings), but real mT5 has a separate `lm_head`. Checked: when the checkpoint has a separate `lm_head` (as google/mt5-small does), it is loaded, saved in every checkpoint, restored on resume and in the final model. The warnings this prints are listed in notebook Step 6. Bengali tokenizer round trip exact, no unknown tokens.
- **2026-12-05: Output-layer check after every model load; validation check before the test set.**
  Decision: new `check_output_layer(model)` in `src/train_mt5.py` stops with an error if `lm_head.weight` is the same tensor as, or equal to, `shared.weight`; called in the notebook after every model load (smoke test A and B, Step 7, Step 10). New notebook Step 9: the final model summarises the first 50 validation articles per language and runs `check_predictions` (nothing saved, no ROUGE); old Steps 9/10 are now 10/11. `save_model_summaries` default split changed from `"test"` to `"validation"`.
  Why: transformers 5.x marks mT5 as tied (see 2026-11-27), so a silent tie would lose the trained output layer; checking it in code is safer than reading warnings. Problems found on validation can be fixed without looking at the test set, so the test set is used only once. The new default means the test set is never used by accident.
  Alternatives: only reading the load warnings (easy to miss); running the checks on the test summaries only (then any fix would be made after seeing the test set).
  Result: in the 2026-12-06 run the output-layer check passed: Step 10 calls `check_output_layer` before writing the test summaries and would have stopped otherwise, and the test summaries were written. The test set was used once (see Log 2026-12-06). Step 9's printout was not saved, so its numbers are not recorded here.
- **2026-12-05: Colab package fix (sentencepiece, transformers pinned) + smoke test result.**
  Decision: in `requirements-colab.txt`, pin `sentencepiece==0.2.1` and `transformers==5.24.1`.
  Why: on Colab, sentencepiece 0.2.3 was built for protobuf >= 7.36 but Colab has protobuf 6.33.6. Loading the mT5 tokenizer then failed with "Detected incompatible Protobuf Gencode/Runtime versions", so transformers fell back to tiktoken and failed. sentencepiece 0.2.1 works with Colab's protobuf. transformers pinned to 5.24.1, the version used for the CPU check (2026-11-27), so a new release cannot change behaviour mid-project.
  Alternatives: upgrade protobuf (risks breaking Colab's own pre-installed packages).
  Result: tokenizer loads. Smoke test (notebook Step 6) passed: `check_output_layer` printed "output layer OK (separate lm_head)", part B resumed from checkpoint-10 and finished at step 20, training loss 19.0 -> 12.7. The 2 summaries at the end of part B (validation articles) contain `<extra_id_0>`, which is expected after only 20 steps (untrained mT5 habit).
- **2026-12-06: First full mT5-small training run (Colab T4).**
  Decision: keep the epoch-4 model (checkpoint-1600) as the final model.
  Why: lowest validation loss, 2.768 (`load_best_model_at_end`). Overfitting from epoch 5: validation loss 2.770 (5) -> 2.805 (6) -> 2.868 (10), while training loss kept falling (2.57 at epoch 4 -> 1.93 at epoch 10).
  Alternatives: the last epoch (10), worse on validation; stopping early (would save GPU time next run, not needed now).
  Result: 10 epochs / 4,000 steps in 53 min (3,185 s) on a T4. Log in `results/scores/mt5small_training_log.csv`.
- **2026-12-06: Length penalty tuned on validation: 1.5.**
  Decision: `LENGTH_PENALTY = 1.5` in `src/train_mt5.py`, passed to `model.generate`.
  Why: tried 1.0 / 1.5 / 2.0 on the 200 validation articles per language (`results/scores/mt5small_validation_length_penalty.csv`). R-1 and R-2 changed by < 0.5 points between the settings (R-L/R-Lsum English was ~0.6 higher at 1.0). 1.5 gives lengths closest to the references on average over both languages (validation references: EN 20.9, BN 21.1 words; model at 1.5: EN 22.4, BN 16.5; average gap 3.1 words vs 5.1 at 1.0 and 3.2 at 2.0). Per language, English is closest at 1.5 and Bengali at 2.0; one setting is used for both. The test set was not used for this choice. The comparison is notebook Step 9b (added after the run, marked as already run).
  Alternatives: 1.0 (the default; summaries too short, BN 13.5 words); 2.0 (English too long, 25.8 words); a different value per language (more settings to explain, little ROUGE gain).
  Result: test summaries EN 23.0 / BN 16.0 words (references 21.6).
- **2026-12-06: Test set scored once with the final model.**
  Decision: accept the mT5 test scores (table in Results).
  Why: output checks passed: 0 empty, 0 `<extra_id..>`, 0 Bengali summaries without Bengali letters; Bengali R-1 16.65 is far above chance (2.25).
  Alternatives: n/a (checks only).
  Result: mT5 beats every baseline on all four measures in both languages; much bigger gap in English (R-1 +7.7 over Lead-3) than Bengali (+1.2). New limitations found by reading outputs (hallucinated names, Bangladesh bias, teaser references): see Limitations.
- **2026-12-06: Significance test (`src/significance.py`).**
  Decision: paired bootstrap, 1,000 resamples, seed 42, mT5-small vs Lead-3, per language and ROUGE type. `src/evaluate.py` got `score_each()` (one score per example); `score()` now averages it (re-run gave an identical `rouge_scores.csv`).
  Why: with only 200 test articles, small gaps may be luck. The bootstrap is simple to explain, needs no assumptions about score distributions and is common in NLP.
  Alternatives: paired t-test (assumes roughly normal differences); permutation test (equally valid, the bootstrap also gives a confidence interval); comparing against all baselines (Lead-3 is the standard one).
  Result: English significant on all four measures (p = 0.001). Bengali significant only for R-L (+2.51, p = 0.001); R-2 borderline (p = 0.046); R-1 and R-Lsum not significant. Table in Results.
- **2026-12-06: Human evaluation kit (`src/human_eval.py`), not yet given to raters.**
  Decision: blind A/B rating of mT5-small vs Lead-3 on 20 random test articles per language (seed 42; 30 in the first version, see the next entry). Raters see exactly the article text mT5 received as input (mT5 tokenizer, cut at 512 tokens like in training and evaluation; "[...]" marks a cut article) and score each summary 1-3 on faithfulness, fluency and main point. A coin flip per article decides which method is A (mT5 is A in 10/20 per language); both summaries are shown on one line. The answer is in `results/human_eval/key_DO_NOT_SHARE.csv`, which is in `.gitignore` (the repository is public); `make` always gives the same key (seed 42), so it can be rebuilt if lost. `python -m src.human_eval make` writes one Excel file per language (Instructions + Ratings sheets, only 1/2/3 accepted); raters save their copy as `results/human_eval/filled/{language}_{name}.xlsx`; `python -m src.human_eval score` un-blinds with the key and writes `results/scores/human_eval.csv` (average per method, language, criterion + Cohen's kappa for 2 raters, Fleiss' kappa for 3+). New local packages: `openpyxl`, and `transformers` + `sentencepiece` + `protobuf` for the mT5 tokenizer only (no torch; same versions as Colab).
  Why: ROUGE cannot see invented facts or bad grammar (see Limitations). Lead-3 because it is the baseline of the main ROUGE comparison and the significance test. Showing the model's exact input means a summary is judged against the same text the model had: an earlier version showed ~150 words, but only 75% of English mT5 summary words appeared in those vs 87% in the full article, so correct facts could have been marked "not supported". Blind rating stops raters' expectations from favouring a method; kappa shows whether the raters' scores can be trusted.
  Alternatives: Lead-1 (same length as mT5, but not the main comparison); a fixed ~150-word excerpt (shorter to read, unfair to mT5, see above); the full article (unfair to mT5 the other way: raters would see facts it never read); decoding the kept tokens back to text (the decoded text differed from the article's own text in 24 English / 27 Bengali of 200 test articles, even ignoring spaces); also rating the reference (more work per rater); a 1-5 scale (harder to agree on, lower kappa); ranking A vs B instead of scoring (gives no per-criterion scores).
  Checked: shown text = model input in all 400 test articles, except at most the last 1-3 tokens when the cut falls inside a word. With fake filled sheets outside the project: 1/2/3-rater cases run, Fleiss' kappa matches a hand-worked example (0.3617), missing or invalid scores stop the script with the item number.
  Known weaknesses: (1) Any lead baseline is copied text: Lead-3 is the first 3 sentences of the article shown, word for word (20/20 per language), so raters may recognise it (the blinding is only partial), and its faithfulness is high by default (it cannot invent facts). (2) Lead-3 is about 3x longer than mT5 (EN 59.9 vs 20.9, BN 47.0 vs 15.5 words, 20-item sheets), which may help it on "main point" and also makes it easy to tell apart. (3) Raters read more (shown text EN 168-362 words, median 330; BN 179-209, median 190), so rating takes longer.
  Result: pending (raters needed).
- **2026-12-06: Human evaluation reduced from 30 to 20 articles per language.**
  Decision: `N_ARTICLES = 20` in `src/human_eval.py`; `make` re-run. The 20 articles are a subset of the earlier 30 (same seed 42), but the A/B coin flips came out differently, so the old key does not fit the new sheets. The kit had not been given to raters yet.
  Why: a shorter task for raters (estimated 40-60 min instead of 60-90), so they are more likely to finish it carefully.
  Alternatives: keep 30 (more reliable averages and kappa, longer task).
  Result: 40 rated summaries per language per rater (was 60). Fewer items make the averages and kappa less certain: a difference between methods must be larger to be convincing. mT5 is A in 10/20 per language; Lead-3 copied word for word in 20/20; no identical summaries.
- **2026-12-06: Chapter 4 figures (`src/make_figures.py`).**
  Decision: two PNG figures (300 dpi) in `results/figures/`, all numbers read from the CSV files (nothing typed by hand); run `python -m src.make_figures`. (1) `loss_curve.png`: training loss as logged (every 50 steps, 80 points) and validation loss at the end of each epoch (10 points) against epochs; the best epoch is marked with a star and a dotted line. (2) `rouge_test.png`: test-set R-1/R-2/R-L/R-Lsum for Lead-3, TextRank and mT5-small (from `results/scores/rouge_scores.csv`), one panel per language, same y-scale in both panels, value on every bar. New local package: `matplotlib`.
  Why: the best epoch is found with the same rule as in training (lowest validation loss: `metric_for_best_model="eval_loss"` in `src/train_mt5.py`), and the script stops with an error if that is not epoch 4, so the figure cannot silently disagree with these notes. The y-axis of the loss curve is cut at 5, because the first logged losses (16.9 at step 50, 6.8 at step 100) would squash the rest of the curve; an arrow and label at the top edge show both values, and a note under the figure says the axis is cut and which rule chose the best epoch. For black-and-white printing everything is grey, and methods/curves also differ by hatch pattern (Lead-3 `///`, TextRank dots, mT5 solid), line style (solid/dashed) and marker (square, star). Lead-1 is left out of the bar chart: Lead-3 is the main comparison.
  Alternatives: one training-loss point per epoch (average of 8 logs; hides the shape and the epoch-1 average ~5.7 is dominated by the first log); a log-scale y-axis (harder to read for examiners); full y-axis without a cut (the interesting part would be flat); only R-1/R-2/R-L in the bar chart.
  Result: figures checked by eye, also converted to greyscale: all labels readable, nothing overlapping. Validation loss is lowest at epoch 4 (2.768) and almost the same at epoch 5 (2.770), then rises while training loss keeps falling (overfitting, visible in the figure).
- **2026-12-08: Human evaluation scored.**
  Decision: 3 raters per language (Ayan, Souvagya, Subhradip rated both English and Bengali); filled sheets in `results/human_eval/filled/`, scored with `python -m src.human_eval score` -> `results/scores/human_eval.csv`. With 3 raters the script uses Fleiss' kappa.
  Checked before scoring: every file name is `{language}_{rater}.xlsx` (one Bengali file was first saved as `bengalii_...` and renamed; contents unchanged); every sheet has items 1-20 with all 6 ratings in 1/2/3 (one English sheet first had 3 blanks, A_main_point of items 7, 8, 16; the rater filled them in, nothing was guessed); article and summary text in every sheet is identical to the original sheet of its language (no edits, no swapped files). Spot check after scoring: mT5 summaries rated 1 really contain wrong facts (e.g. English item 3: growth "0.5%" where the article says 0.9%, plus an invented "Bank of Africa" committee; Bengali item 4: "Joint Arab List" where the article names Raam / United Arab List).
  Result: Lead-3 beats mT5-small on all three criteria in both languages; mT5 faithfulness 1.10 (EN) / 1.60 (BN) vs Lead-3 3.00 / 2.98. Table in Results. Bengali mT5 is less unfaithful than English partly because many Bengali summaries copy the article's first sentence (e.g. item 9). Keep in mind the known weaknesses from 2026-12-06: Lead-3 is copied text (cannot invent facts, partly recognisable, so blinding is only partial) and about 3x longer than mT5 (EN 59.9 vs 20.9, BN 47.0 vs 15.5 words, 20-item sheets), which helps it on "main point".
- **2026-12-08: Model uploaded to the HF Hub; Gradio demo built (`demo/`, not yet deployed).**
  Decision: the final model (epoch 4, from Drive `models/mt5small-final`) was uploaded to the Hugging Face Hub as `Sub71/songkhep-mt5-small` (public). `demo/` is a self-contained Hugging Face Space ("Songkhep", Gradio 6.33.0, CPU): `app.py` (the page), `baselines.py` (copies of `tokenize`, `split_sentences`, `lead3`, `textrank` from `src/`), `examples.json` (the first test article of each language, not hand-picked), `requirements.txt`, `README.md` (Space header, links, XL-Sum source and licence). Paste an article -> the mT5-small summary, with Lead-3 and TextRank side by side, and a visible warning that mT5 summaries may contain factual errors (human evaluation above). The language (needed for sentence splitting) is detected from the alphabet: Bengali if the text has more Bengali than Latin letters. The page also says how many tokens the article has and whether mT5 read all of it (limit 512).
  Same as the test-set evaluation (`generate_summaries` in `src/train_mt5.py`): plain article with no prefix, NFC + strip (as `clean_text`), cut at 512 tokens, beam search 4, `max_new_tokens` 128, `no_repeat_ngram_size` 3, `length_penalty` 1.5, `skip_special_tokens`. Model loaded like notebook Steps 9-10 (plain `from_pretrained`, transformers 5.24.1), then `check_output_layer` (copied); if it fails, the page shows an error and makes no summaries.
  Why: a live demo for the presentation (Week 4). Copies instead of imports because a Space only gets the `demo/` folder. CPU-only torch because the free Space has no GPU.
  Checked (locally, without the 1.2 GB model): copied functions identical to `src/` (compared ignoring comments); demo Lead-3/TextRank = saved test summaries for 200/200 articles per language and method; Hub tokenizer gives the same token IDs as `google/mt5-small` on all 400 test articles; Hub `config.json` says `tie_word_embeddings: true` (the 5.x quirk) but `model.safetensors` stores a separate `lm_head.weight` (read from the file header only, 300.2M parameters); language detection correct on 400/400 test articles. With a tiny random mT5 in a throwaway environment (torch 2.15.0 CPU, gradio 6.33.0): separate `lm_head` -> loaded unchanged, the five settings above reach `generate()`, input cut to 512 tokens; no `lm_head` in the file -> transformers ties it, the check fails, the page shows the error and no summaries; the page's `/summarize` endpoint returns all four outputs. Not tested: the real model's summaries and speed on the Space (needs the download / deployment).
  Expected mT5 output for the two examples (from `results/summaries/mt5small_*_test.jsonl`; the live Space should show the same text):
    English (world-us-canada-38697908): "US President Donald Trump has repeatedly rejected Donald Trump's inauguration speech in the Dark Night Rises, according to the BBC News."
    Bengali (news-45155508): "চীনা প্রেসিডেন্ট শি জিনপিংয়ের বিরুদ্ধে জাতিসংঘের মানবাধিকার বিষয়ক কমিটির সদস্য গে ম্যাকডুগাল অভিযোগ করেছে, চীন এবং অন্যান্য মুসলিমদের গণহারে ধরে বিভিন্ন বন্দীশিবিরে আটকের শিকার হচ্ছে।"
  Small differences are possible: the test summaries were made on a Colab GPU in batches of 16 (shorter articles padded), the Space uses a CPU and one article at a time. The calculations are the same, but the computer rounds the numbers slightly differently, and if two beams have almost the same score, a different word can win. Expect the same text; a different word or ending does not by itself mean a wrong setting.
  `use_cache=True` is passed to `generate()` in the demo (not in the test-set evaluation): the uploaded `config.json` has `use_cache: false`, so without it the model recomputes all earlier summary tokens at every step, which is slow on a CPU. The cache only stores those earlier results (keys/values) so they are not recomputed; beams, length penalty etc. are unchanged. Checked with the tiny random mT5 on the two examples: identical output token IDs with and without the cache, ~4x faster (EN 21.5 s -> 5.9 s). Like the CPU/GPU point above, it can at most cause tiny rounding differences.
  Licence: the Space is marked `cc-by-nc-sa-4.0` (`demo/README.md`), the same as XL-Sum, because it shows two XL-Sum articles.
  Both examples show the known faithfulness problem: the English summary says Trump "repeatedly rejected" his own inauguration speech (the article says nothing like this; "The Dark Night Rises" itself is in the article, a comparison made on Twitter); the Bengali one says the accusation was made against President Xi Jinping (the article only says detainees were forced to swear loyalty to him).
- **2026-12-08: Demo runs from Colab, not a Hugging Face Space.**
  Decision: no Space. Hugging Face Spaces now need a paid plan for Gradio apps, so the demo is started from Colab with `notebooks/04_demo_colab.ipynb`: clone/pull the repo, install the demo packages, run `python -u demo/app.py --share`, which prints a temporary public `https://....gradio.live` link. `app.py` got a `--share` flag (`launch(share=True)`); without it, `launch()` is called exactly as before. `gradio==6.33.0` is now in `demo/requirements.txt` (a Space used to install it from the README header). The Space header was removed from `demo/README.md` (it only works on Spaces); the CC BY-NC-SA 4.0 licence is now stated in the text. README.md got a "Demo (runs on Colab)" section.
  Why: Colab is free and we already use it. The link works only while the last notebook cell runs, so start the notebook ~5 minutes before a presentation (installing, 1.2 GB model download, loading). CPU or T4 runtime both work; the model runs on the CPU in both cases (as tested on the PC), so a CPU runtime is enough. `-u`: without it Python holds printed lines back when its output goes to a notebook cell, so the link could appear late.
  Keeping Colab's torch: `demo/requirements.txt` pins `torch==2.15.0` from the CPU-only index (for PCs); on Colab that would replace Colab's GPU torch. The notebook installs every line except the two torch lines, with a pip constraint `torch==<Colab's version>`, and then checks in a fresh Python process that torch is unchanged. Other pins vs Colab: transformers 5.24.1 and sentencepiece 0.2.1 are the versions notebook 03 already installed on Colab; protobuf is not pinned (keeps Colab's); nltk, networkx, scikit-learn and gradio are pinned to the tested versions and may replace Colab's copies (none of them needs a particular torch).
  Checked on the PC (throwaway environment, torch 2.15.0+cpu standing in for Colab's torch): the filter keeps all other lines and drops only the torch lines; with the constraint, `pip install --dry-run` resolves and keeps the installed torch; a requirement asking for a different torch makes pip stop with "ResolutionImpossible" instead of replacing it; `app.py` without/with `--share` calls `launch()` / `launch(share=True)` (launch replaced by a recorder, no public link opened). Not tested: the notebook on Colab itself (needs a Colab session).
  Alternatives: a paid Space (costs money); Kaggle (no public link as simple as Gradio's share link); running the demo on the PC during the presentation (works too, see `demo/README.md`, but depends on the PC and its network).
- **2026-12-08: Demo uses the GPU when there is one.**
  Decision: `demo/app.py` moves the model (and each article's token IDs) to `cuda` if `torch.cuda.is_available()`, else stays on the CPU, and prints `Using device: ...` at startup. Same rule as notebook 03 (Steps 9-10). Notebook 04 now recommends a T4 runtime (metadata set to T4, like notebook 03); a CPU runtime still works. This replaces "the model runs on the CPU in both cases" in the previous entry.
  Why: faster summaries in the presentation, and closer to how the test summaries were made (Colab GPU), so the two examples are more likely to match NOTES.md word for word (the batch-of-16 padding difference remains).
  Checked on the PC (no GPU): CPU path with the tiny random mT5 (`Using device: cpu`, summaries made, web page call works). Not tested: the GPU path (needs Colab).
- **2026-12-08: Fix in notebook 04, Step 2.** The `"\n"` in `f.write(f"torch=={TORCH_VERSION}\n")` had been saved as a real line break in the notebook file, so Colab stopped with "SyntaxError: unterminated f-string literal". Now `print(f"torch=={TORCH_VERSION}", file=f)` (no escape needed). Checked: every code cell of notebooks 03 and 04 (14 + 3) compiles after IPython turns `!`/`%` lines into Python (the same translation Colab does); the same check reports the old Step 2 as broken, so it would have caught this.
- **2026-12-08: Demo verified on Colab (T4).**
  Result: `notebooks/04_demo_colab.ipynb` run on a Colab T4 runtime with the fixed Step 2 (commit `1009218`, on GitHub). Startup printed `Using device: cuda` and `output layer OK (separate lm_head)`, so the trained output layer of `Sub71/songkhep-mt5-small` was loaded (not tied). Both examples gave exactly the mT5 summaries recorded above (entry "Model uploaded to the HF Hub; Gradio demo built", Expected mT5 output), word for word, so the demo uses the same model and settings as the test-set evaluation.
  This closes the "Not tested" points of the earlier entries: the real model's `lm_head` check, the GPU path, and the notebook on Colab. Still not measured: how long one summary takes.
