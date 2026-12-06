"""
Is mT5 really better than Lead-3, or could the difference be luck?
A paired bootstrap test, for each language and each ROUGE type.

The problem in simple words:
    We have only 200 test articles per language. If we had picked 200
    different articles, the scores would be a bit different. So when mT5
    beats Lead-3 by, say, 1 point, is that a real difference or just luck
    in which 200 articles we happened to test on?

What "paired" means:
    Both methods summarised the SAME 200 articles. So for every article we
    can compute   difference = mT5 score - Lead-3 score.
    Comparing article by article removes the effect of easy and hard
    articles (an easy article gives both methods a high score).
    The average of these 200 differences is the "mean difference".

What "bootstrap" means:
    We pretend our 200 articles are the whole world and draw a new
    "test set" of 200 articles from them at random, WITH replacement
    (some articles get picked twice, some not at all). We compute the
    mean difference on this new test set. We repeat this 1,000 times
    (seed 42, so the result can be repeated). The 1,000 mean differences
    show how much the result could change with a different test set.

What we report:
    mean_diff : mT5 minus Lead-3 on the real 200 articles (> 0 = mT5 better).
    95% CI    : the middle 95% of the 1,000 resampled mean differences
                (from the 2.5th to the 97.5th percentile). If the whole
                interval is above 0, mT5 is better on almost every
                resampled test set.
    p-value   : "if the two methods were really equally good, how often
                would we see a difference as big as ours just by luck?"
                To imagine "equally good", we shift the 1,000 resampled
                differences so their average is 0, then count how many are
                at least as far from 0 as the real difference (either side).
                Small p (below 0.05) = unlikely to be luck = "significant".
                +1 on top and bottom counts the real result itself, so p is
                never exactly 0: with 1,000 resamples the smallest p is ~0.001.

How to run (from the project folder), after src.evaluate:
    python -m src.significance
Writes results/scores/significance.csv
"""

import json
import os

import numpy as np
import pandas as pd

from src.data_utils import LANGUAGES
from src.evaluate import ROUGE_TYPES, SUMMARIES_DIR, score_each

NUM_RESAMPLES = 1000
SEED = 42
METHOD_A = "mt5small"  # the method we test
METHOD_B = "lead3"     # the baseline we compare against
SPLIT = "test"
OUTPUT_PATH = os.path.join("results", "scores", "significance.csv")


def load_summaries(method, language):
    """Read results/summaries/{method}_{language}_test.jsonl as a list of rows."""
    path = os.path.join(SUMMARIES_DIR, f"{method}_{language}_{SPLIT}.jsonl")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def paired_bootstrap(differences, rng):
    """
    Bootstrap test on a list of per-article differences (A - B).
    Returns (mean difference, CI low, CI high, p-value).
    """
    differences = np.array(differences)
    n = len(differences)
    observed = differences.mean()

    # 1,000 random test sets: each row = 200 article positions drawn with replacement.
    picks = rng.integers(0, n, size=(NUM_RESAMPLES, n))
    resampled_means = differences[picks].mean(axis=1)

    # 95% confidence interval: the middle 95% of the resampled means.
    ci_low, ci_high = np.percentile(resampled_means, [2.5, 97.5])

    # p-value: shift the resampled means so they average 0 ("no real difference"),
    # then count how often luck alone gives a difference as big as the real one.
    shifted = resampled_means - observed
    as_big = np.sum(np.abs(shifted) >= abs(observed))
    p_value = (as_big + 1) / (NUM_RESAMPLES + 1)
    return observed, ci_low, ci_high, p_value


def run():
    results = []
    for language in LANGUAGES:
        rows_a = load_summaries(METHOD_A, language)
        rows_b = load_summaries(METHOD_B, language)
        # Paired test: both files must cover the same articles in the same order.
        assert [r["id"] for r in rows_a] == [r["id"] for r in rows_b], "articles do not match"

        scores_a = score_each([r["reference"] for r in rows_a],
                              [r["prediction"] for r in rows_a], language)
        scores_b = score_each([r["reference"] for r in rows_b],
                              [r["prediction"] for r in rows_b], language)

        # Same seed for every language, so each language's result can be repeated alone.
        rng = np.random.default_rng(SEED)
        for rouge_type in ROUGE_TYPES:
            differences = [a[rouge_type] - b[rouge_type] for a, b in zip(scores_a, scores_b)]
            mean_diff, ci_low, ci_high, p_value = paired_bootstrap(differences, rng)
            results.append({
                "language": language, "rouge_type": rouge_type,
                "comparison": f"{METHOD_A} - {METHOD_B}", "n": len(differences),
                "mean_diff": round(mean_diff, 2),
                "ci95_low": round(ci_low, 2), "ci95_high": round(ci_high, 2),
                "p_value": round(p_value, 4),
            })

    table = pd.DataFrame(results)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    table.to_csv(OUTPUT_PATH, index=False)
    print(f"Paired bootstrap, {NUM_RESAMPLES} resamples, seed {SEED}  (ROUGE F1 x 100)")
    print(table.to_string(index=False))
    print(f"\nSaved to {OUTPUT_PATH}")
    return table


if __name__ == "__main__":
    run()
