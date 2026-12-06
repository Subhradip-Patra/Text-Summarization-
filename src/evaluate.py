"""
ROUGE evaluation that works for both English and Bengali.

What ROUGE measures (all scores are F1, from 0 to 100, higher is better):
    ROUGE-1    : overlap of single words with the reference summary.
    ROUGE-2    : overlap of two-word phrases.
    ROUGE-L    : the longest sequence of words that appears in both texts
                 in the same order (gaps allowed).
    ROUGE-Lsum : ROUGE-L done sentence by sentence, then combined.
                 Needs sentences separated by "\n".

Why not use rouge-score with its default settings:
    Its default tokenizer keeps only a-z and 0-9, so every Bengali text
    becomes empty and scores 0. We give it our own tokenizer (text_utils.py).

No stemming ("running" -> "run"): the rouge-score stemmer only works for
English. We use the same settings for both languages, so English scores
are a little lower than in papers that use stemming (see NOTES.md).

How to run (from the project folder), after src.baselines:
    python -m src.evaluate
This scores every file in results/summaries/ and writes
results/scores/rouge_scores.csv
"""

import glob
import json
import os

import pandas as pd
from rouge_score import rouge_scorer

from src.text_utils import MultilingualTokenizer, split_sentences

ROUGE_TYPES = ["rouge1", "rouge2", "rougeL", "rougeLsum"]

SUMMARIES_DIR = os.path.join("results", "summaries")
SCORES_PATH = os.path.join("results", "scores", "rouge_scores.csv")


def one_sentence_per_line(text, language):
    """Put every sentence on its own line (needed for ROUGE-Lsum)."""
    return "\n".join(split_sentences(text, language))


def score_each(references, predictions, language):
    """
    ROUGE F1 scores (x 100) for EACH example separately (not averaged).

    references[i] is the human summary for predictions[i].
    Returns a list with one dictionary per example, like
    [{"rouge1": 30.1, "rouge2": 10.2, ...}, ...].
    Used by score() below and by the significance test (src/significance.py).
    """
    scorer = rouge_scorer.RougeScorer(
        ROUGE_TYPES, use_stemmer=False, tokenizer=MultilingualTokenizer()
    )
    per_example = []
    for ref, pred in zip(references, predictions):
        # Same sentence splitting for every method (baselines and mT5).
        ref = one_sentence_per_line(ref, language)
        pred = one_sentence_per_line(pred, language)
        result = scorer.score(ref, pred)  # note: reference (target) first
        per_example.append({t: 100 * result[t].fmeasure for t in ROUGE_TYPES})
    return per_example


def score(references, predictions, language):
    """
    Average ROUGE F1 scores (x 100) over a list of examples.

    Returns a dictionary like {"rouge1": 30.1, "rouge2": 10.2, ...}.
    """
    per_example = score_each(references, predictions, language)
    n = len(per_example)
    return {t: round(sum(s[t] for s in per_example) / n, 2) for t in ROUGE_TYPES}


def evaluate_file(path):
    """
    Score one summaries file. The file name tells us what it is:
    {method}_{language}_{split}.jsonl, e.g. lead3_bengali_test.jsonl
    """
    name = os.path.basename(path).replace(".jsonl", "")
    method, language, split = name.rsplit("_", 2)
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    references = [r["reference"] for r in rows]
    predictions = [r["prediction"] for r in rows]
    result = {"method": method, "language": language, "split": split, "n": len(rows)}
    result.update(score(references, predictions, language))
    return result


def evaluate_all():
    """Score every file in results/summaries/ and save one table."""
    paths = sorted(glob.glob(os.path.join(SUMMARIES_DIR, "*.jsonl")))
    table = pd.DataFrame([evaluate_file(p) for p in paths])
    table = table.sort_values(["language", "split", "method"])
    os.makedirs(os.path.dirname(SCORES_PATH), exist_ok=True)
    table.to_csv(SCORES_PATH, index=False)
    print(table.to_string(index=False))
    print(f"\nSaved to {SCORES_PATH}")
    return table


if __name__ == "__main__":
    evaluate_all()
