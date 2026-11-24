"""
Extractive baselines: Lead-1, Lead-3 and TextRank.

"Extractive" means the summary is made of sentences copied from the
article. No sentence is rewritten. These simple methods are the yardstick
that the fine-tuned mT5 model has to beat.

    Lead-1   : the first sentence of the article.
               (XL-Sum reference summaries are one sentence long.)
    Lead-3   : the first three sentences. News articles put the key facts
               first, so this is a strong, standard baseline.
    TextRank : the three most "central" sentences, i.e. the ones most
               similar to the rest of the article (see textrank() below).

How to run (from the project folder):
    python -m src.baselines
This writes results/summaries/{method}_{language}_test.jsonl
"""

import json
import os

import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_utils import LANGUAGES, load_sample
from src.text_utils import split_sentences, tokenize

# Where the summaries are saved.
SUMMARIES_DIR = os.path.join("results", "summaries")

# We summarise the test split. The baselines have no settings to tune,
# so they do not need the validation split.
SPLIT = "test"


# ---------------------------------------------------------------------------
# Lead-1 and Lead-3
# ---------------------------------------------------------------------------

def lead_n(text, language, n):
    """Return the first n sentences of the article (as a list)."""
    return split_sentences(text, language)[:n]


def lead1(text, language):
    return lead_n(text, language, 1)


def lead3(text, language):
    return lead_n(text, language, 3)


# ---------------------------------------------------------------------------
# TextRank
# ---------------------------------------------------------------------------

def textrank(text, language, n=3):
    """
    Return the n most central sentences, in the order they appear in the article.

    Steps:
      1. Split the article into sentences.
      2. Turn every sentence into a TF-IDF vector (a list of numbers saying
         how important each word is in that sentence).
      3. Measure how similar every pair of sentences is (cosine similarity).
      4. Build a graph: sentences are nodes, similarities are edge weights.
         Run PageRank: a sentence scores high if it is similar to many
         other high-scoring sentences.
      5. Keep the n best sentences, put back in article order.
    """
    # Step 1
    sentences = split_sentences(text, language)
    if len(sentences) <= n:
        return sentences  # nothing to choose, keep all of them

    # Step 2. We pass our own tokenize(): sklearn's default word rule
    # breaks Bengali words apart (see text_utils.py).
    vectorizer = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
    vectors = vectorizer.fit_transform(sentences)

    # Step 3: a square table, similarity[i][j] between sentence i and j.
    similarity = cosine_similarity(vectors)
    for i in range(len(sentences)):
        similarity[i][i] = 0  # a sentence should not "vote" for itself

    # Step 4
    graph = nx.from_numpy_array(similarity)  # edge weights = similarities
    scores = nx.pagerank(graph, weight="weight")  # {sentence index: score}

    # Step 5: indexes of the n highest scores, then sorted back into
    # article order so the summary reads naturally.
    best = sorted(scores, key=lambda i: scores[i], reverse=True)[:n]
    return [sentences[i] for i in sorted(best)]


# The three methods, by the name used in file names and score tables.
METHODS = {
    "lead1": lead1,
    "lead3": lead3,
    "textrank": textrank,
}


# ---------------------------------------------------------------------------
# Run every method on every language and save the summaries
# ---------------------------------------------------------------------------

def summaries_path(method, language, split=SPLIT):
    return os.path.join(SUMMARIES_DIR, f"{method}_{language}_{split}.jsonl")


def run_baselines():
    os.makedirs(SUMMARIES_DIR, exist_ok=True)
    for language in LANGUAGES:
        examples = load_sample(language, SPLIT)
        for method, summarise in METHODS.items():
            path = summaries_path(method, language)
            with open(path, "w", encoding="utf-8") as f:
                for ex in examples:
                    sentences = summarise(ex["text"], language)
                    row = {
                        "id": ex["id"],
                        "reference": ex["summary"],
                        # One sentence per line: ROUGE-Lsum needs the
                        # sentences separated by "\n".
                        "prediction": "\n".join(sentences),
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"Saved {len(examples)} summaries to {path}")


if __name__ == "__main__":
    run_baselines()
