"""
Fine-tune mT5-small to write summaries in English and Bengali.

What this file does (the notebook 03_finetune_mt5_colab.ipynb calls
these functions in order):
    1. load_mixed_split()     read our English + Bengali samples and mix them
    2. token_length_report()  check how long articles/summaries are in tokens
    3. tokenize_dataset()     turn text into token IDs (numbers) for mT5
    4. make_trainer()         set up Hugging Face's Seq2SeqTrainer, which runs
                              the training loop and saves checkpoints
    5. latest_checkpoint()    find the newest checkpoint, to resume training
                              after Colab disconnects
    6. generate_summaries()   let the trained model write summaries
    7. save_model_summaries() write them in the same file format as the
                              baselines, so src/evaluate.py scores them
    8. check_predictions()    simple sanity checks before we trust ROUGE
    Also: check_output_layer() is called right after every model load, to
    make sure mT5's output layer was not wrongly tied to the input embeddings.

Why ONE model for both languages:
    mT5 is multilingual (pre-trained on 101 languages), so one model can
    learn both. It needs half the GPU time and Drive space of two models,
    and it matches the project idea of a multilingual summarizer.
    Training examples from both languages are shuffled together.

Runs on a GPU (Colab or Kaggle), not on the local PC. See NOTES.md
(Settings > mT5 training settings) for every setting in simple words.
"""

import os
import re

import torch
from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

from src.data_utils import LANGUAGES, load_sample, save_jsonl
from src.evaluate import SUMMARIES_DIR


# ---------------------------------------------------------------------------
# Settings (explained in simple words in NOTES.md)
# ---------------------------------------------------------------------------

MODEL_NAME = "google/mt5-small"  # 300M parameters; fits on a free T4 GPU

# Longest input / output, in tokens (word pieces). Longer texts are cut.
# Bengali needs ~2.6 tokens per word (English ~1.6), so a ~21-word Bengali
# summary is ~56 tokens; the longest Bengali train summary is 106 tokens.
# 128 means no reference summary is cut (64 would cut 33% of Bengali ones).
MAX_ARTICLE_TOKENS = 512
MAX_SUMMARY_TOKENS = 128

SEED = 42  # same seed as the data sampling, so runs can be repeated

# Training settings
LEARNING_RATE = 5e-4   # how big a step the model takes when it learns
BATCH_SIZE = 8         # examples looked at together before each step
EPOCHS = 10            # how many times the model sees all training data
WARMUP_STEPS = 200     # first steps use a smaller learning rate (~5% of 4,000)
WEIGHT_DECAY = 0.01    # gently pulls weights towards 0 (less overfitting)

# Generation (writing summaries) settings
NUM_BEAMS = 4              # beam search: keep the 4 best partial summaries
NO_REPEAT_NGRAM_SIZE = 3   # never repeat the same 3 tokens in a row
# Beam search compares summaries by score / length**LENGTH_PENALTY.
# Above 1.0 favours longer summaries. 1.5 was chosen on the validation set
# (not the test set): ROUGE barely changed, lengths came closest to the
# ~21-word references. See NOTES.md, Log 2026-12-06.
LENGTH_PENALTY = 1.5

# Our name for this method in results/summaries/ and the scores table.
# No "_" in it: evaluate.py reads method_language_split from the file name.
METHOD_NAME = "mt5small"


# ---------------------------------------------------------------------------
# Step 1: load the data (both languages mixed)
# ---------------------------------------------------------------------------

def load_mixed_split(split, limit_per_language=None):
    """
    Load one split for English and Bengali and put them in one list.

    limit_per_language: take only the first N examples of each language
    (used for the quick smoke test). None = all.
    Each example keeps a "language" field so we can check results per language.
    """
    rows = []
    for language in LANGUAGES:
        examples = load_sample(language, split)
        if limit_per_language is not None:
            examples = examples[:limit_per_language]
        for ex in examples:
            rows.append({"id": ex["id"], "language": language,
                         "text": ex["text"], "summary": ex["summary"]})
    # No shuffling here: the Trainer shuffles the training data every epoch.
    return rows


# ---------------------------------------------------------------------------
# Step 2: how long are the texts in tokens?
# ---------------------------------------------------------------------------

def percentile(sorted_values, p):
    """The value below which p% of the (sorted) values fall."""
    index = round(p / 100 * (len(sorted_values) - 1))
    return sorted_values[index]


def token_length_report(tokenizer, rows):
    """
    Print token counts of articles and summaries, per language.

    Why: mT5 reads text as tokens (word pieces), not words. Bengali usually
    needs more tokens per word than English. This tells us how many
    articles/summaries are cut by MAX_ARTICLE_TOKENS / MAX_SUMMARY_TOKENS.
    """
    for language in LANGUAGES:
        lang_rows = [r for r in rows if r["language"] == language]
        for field, limit in [("text", MAX_ARTICLE_TOKENS), ("summary", MAX_SUMMARY_TOKENS)]:
            lengths = sorted(len(tokenizer(r[field]).input_ids) for r in lang_rows)
            too_long = sum(1 for n in lengths if n > limit)
            print(
                f"{language:8} {field:8} median={percentile(lengths, 50):5}  "
                f"90%={percentile(lengths, 90):5}  max={lengths[-1]:5}  "
                f"longer than {limit}: {100 * too_long / len(lengths):5.1f}%"
            )


# ---------------------------------------------------------------------------
# Step 3: text -> token IDs
# ---------------------------------------------------------------------------

def tokenize_dataset(rows, tokenizer):
    """
    Turn a list of examples into a Hugging Face Dataset of token IDs.

    input_ids : the article as numbers (cut at MAX_ARTICLE_TOKENS)
    labels    : the reference summary as numbers (cut at MAX_SUMMARY_TOKENS);
                this is what the model must learn to produce.
    """
    def tokenize_batch(batch):
        model_inputs = tokenizer(batch["text"], max_length=MAX_ARTICLE_TOKENS, truncation=True)
        targets = tokenizer(text_target=batch["summary"], max_length=MAX_SUMMARY_TOKENS, truncation=True)
        model_inputs["labels"] = targets["input_ids"]
        return model_inputs

    dataset = Dataset.from_list(rows)
    # Keep only the token columns; the trainer cannot use raw text.
    return dataset.map(tokenize_batch, batched=True, remove_columns=dataset.column_names)


# ---------------------------------------------------------------------------
# Step 4: the trainer
# ---------------------------------------------------------------------------

def make_training_args(output_dir, smoke_test_steps=None):
    """
    All training settings in one place.

    output_dir: where checkpoints are saved. In the notebook this is a
                folder on Google Drive, so it survives a Colab disconnect.
    smoke_test_steps: if a number is given, train only that many steps and
                save every 5 steps (a quick test that the code works).
    """
    if smoke_test_steps is None:
        # Real run: check validation loss and save a checkpoint every epoch.
        schedule = dict(num_train_epochs=EPOCHS, eval_strategy="epoch",
                        save_strategy="epoch", logging_steps=50)
    else:
        schedule = dict(max_steps=smoke_test_steps, eval_strategy="steps", eval_steps=5,
                        save_strategy="steps", save_steps=5, logging_steps=5)

    return Seq2SeqTrainingArguments(
        output_dir=output_dir,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        warmup_steps=WARMUP_STEPS if smoke_test_steps is None else 0,
        weight_decay=WEIGHT_DECAY,
        optim="adamw_torch",      # AdamW optimizer (the standard choice)
        fp16=False,               # mT5 gives NaN (broken) loss in fp16
        bf16=False,               # the T4 GPU has no bf16, so we use fp32
        save_total_limit=2,       # keep only the best + the newest checkpoint
        load_best_model_at_end=True,       # at the end, go back to the best epoch
        metric_for_best_model="eval_loss",  # "best" = lowest validation loss
        greater_is_better=False,
        seed=SEED,
        report_to="none",         # no online logging services
        **schedule,
    )


def make_trainer(model, tokenizer, train_dataset, val_dataset, training_args):
    """
    Put model, data and settings together in a Seq2SeqTrainer.

    The data collator pads the examples in a batch to the same length.
    Padding in the labels becomes -100, which tells the loss to ignore it.
    """
    collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    return Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )


# ---------------------------------------------------------------------------
# Step 5: resume after a disconnect
# ---------------------------------------------------------------------------

def latest_checkpoint(output_dir):
    """
    Path of the newest checkpoint in output_dir, or None if there is none.

    A checkpoint folder (e.g. checkpoint-800) holds the model weights, the
    optimizer state, the learning-rate schedule and the step number, so
    trainer.train(resume_from_checkpoint=...) continues exactly from there.
    """
    if not os.path.isdir(output_dir):
        return None
    return get_last_checkpoint(output_dir)


# ---------------------------------------------------------------------------
# Check after every model load: mT5 must keep its own output layer
# ---------------------------------------------------------------------------

def check_output_layer(model):
    """
    Stop with an error if the output layer is tied to the input embeddings.

    model.shared  = input embeddings (token ID -> vector)
    model.lm_head = output layer     (vector -> score for every token)
    Real mT5 has a SEPARATE lm_head, but transformers 5.x marks mT5 as
    "tied" (see NOTES.md, 2026-11-27). If they were tied, the model would
    silently lose its trained output layer.
    """
    output_weight = model.lm_head.weight
    input_weight = model.shared.weight
    # "is": the same tensor object in memory, i.e. tied.
    assert output_weight is not input_weight, "lm_head is tied to shared (same tensor)"
    # torch.equal: different objects but identical numbers, i.e. a copy.
    assert not torch.equal(output_weight, input_weight), "lm_head has the same values as shared"
    print("output layer OK (separate lm_head)")


# ---------------------------------------------------------------------------
# Step 6: write summaries with the trained model
# ---------------------------------------------------------------------------

def generate_summaries(model, tokenizer, articles, batch_size=16):
    """
    Let the model write one summary per article.

    Beam search: instead of always picking the single most likely next
    token, keep the NUM_BEAMS most likely partial summaries and pick the
    best complete one at the end.
    """
    model.eval()  # switch off training-only behaviour (dropout)
    summaries = []
    for start in range(0, len(articles), batch_size):
        batch = articles[start:start + batch_size]
        inputs = tokenizer(batch, max_length=MAX_ARTICLE_TOKENS, truncation=True,
                           padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():  # no learning here, so no gradients needed
            output_ids = model.generate(
                **inputs,
                num_beams=NUM_BEAMS,
                max_new_tokens=MAX_SUMMARY_TOKENS,
                no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
                length_penalty=LENGTH_PENALTY,
            )
        # Token IDs -> text. skip_special_tokens removes <pad>, </s> etc.
        texts = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        summaries.extend(t.strip() for t in texts)
        print(f"  {min(start + batch_size, len(articles))}/{len(articles)} done")
    return summaries


# ---------------------------------------------------------------------------
# Step 7: save in the baselines' format
# ---------------------------------------------------------------------------

def save_model_summaries(model, tokenizer, language, split="validation"):
    """
    Summarise one language's split and save it as
    results/summaries/mt5small_{language}_{split}.jsonl

    The default is "validation", so the test set is only used when the
    notebook asks for it on purpose (split="test", once, at the very end).

    Same columns as the baselines (id, reference, prediction), so
    src/evaluate.py scores mT5 exactly like Lead-3 and TextRank.
    (No need to put sentences on separate lines: evaluate.py does that.)
    """
    examples = load_sample(language, split)
    print(f"Summarising {len(examples)} {language} {split} articles...")
    predictions = generate_summaries(model, tokenizer, [ex["text"] for ex in examples])
    rows = [{"id": ex["id"], "reference": ex["summary"], "prediction": pred}
            for ex, pred in zip(examples, predictions)]
    os.makedirs(SUMMARIES_DIR, exist_ok=True)
    path = os.path.join(SUMMARIES_DIR, f"{METHOD_NAME}_{language}_{split}.jsonl")
    save_jsonl(rows, path)
    print(f"Saved to {path}")
    return rows


# ---------------------------------------------------------------------------
# Step 8: sanity checks before trusting the ROUGE scores
# ---------------------------------------------------------------------------

BENGALI_LETTER = re.compile(r"[ঀ-৿]")  # the Unicode block for Bengali


def check_predictions(rows, language, n_examples=5):
    """
    Print simple checks of the model's summaries:
      - empty summaries (should be 0)
      - leftover special tokens like <extra_id_0> (an untrained-mT5 habit)
      - for Bengali: summaries with no Bengali letters (wrong language)
      - average length in words vs the reference summaries (~21 words)
      - a few examples to read by eye
    """
    predictions = [r["prediction"] for r in rows]
    references = [r["reference"] for r in rows]
    empty = sum(1 for p in predictions if not p.strip())
    special = sum(1 for p in predictions if "<extra_id" in p)
    avg_pred = sum(len(p.split()) for p in predictions) / len(predictions)
    avg_ref = sum(len(r.split()) for r in references) / len(references)

    print(f"--- {language}: {len(rows)} summaries ---")
    print(f"empty: {empty}   with <extra_id..>: {special}")
    if language == "bengali":
        no_bengali = sum(1 for p in predictions if not BENGALI_LETTER.search(p))
        print(f"without any Bengali letter: {no_bengali}")
    print(f"average words: model {avg_pred:.1f}  vs  reference {avg_ref:.1f}")
    for r in rows[:n_examples]:
        print(f"\nREFERENCE : {r['reference']}\nMODEL     : {r['prediction']}")
