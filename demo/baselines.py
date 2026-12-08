"""
Lead-3 and TextRank for the demo: COPIES of the project code.

The Hugging Face Space only gets the demo/ folder, so it cannot import from
src/. These functions are copied without changes from:
    tokenize(), split_sentences(), BENGALI_SENTENCE_END  <- src/text_utils.py
    lead_n(), lead3(), textrank()                        <- src/baselines.py
If you change them in src/, change them here too, or the demo and the
test-set results will no longer match. (Only comments were shortened.)
"""

import re
import unicodedata

import networkx as nx
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# From src/text_utils.py
# ---------------------------------------------------------------------------

def tokenize(text):
    """
    Split a text into a list of lowercase words. Works for English and Bengali.
    Keeps letters (L), marks (M, e.g. Bengali vowel signs) and numbers (N);
    every other character becomes a space. Then splits on spaces.
    """
    text = unicodedata.normalize("NFC", text).lower()
    kept = []
    for ch in text:
        if unicodedata.category(ch)[0] in ("L", "M", "N"):
            kept.append(ch)
        else:
            kept.append(" ")
    return "".join(kept).split()


# Bengali: a sentence ends with "।", "?" or "!" (optionally followed by a
# closing quote mark) and then a space. We do NOT split on "." in Bengali.
BENGALI_SENTENCE_END = re.compile(r"(?<=[।?!])\s+|(?<=[।?!][\"'”’])\s+")


def split_sentences(text, language):
    """
    Split an article into a list of sentences.
    English: NLTK's trained splitter (needs nltk.download("punkt_tab")).
    Bengali: the simple rule above.
    """
    if language == "english":
        sentences = nltk.sent_tokenize(text, language="english")
    elif language == "bengali":
        sentences = BENGALI_SENTENCE_END.split(text)
    else:
        raise ValueError(f"Unknown language: {language}")
    return [s.strip() for s in sentences if s.strip()]


# ---------------------------------------------------------------------------
# From src/baselines.py
# ---------------------------------------------------------------------------

def lead_n(text, language, n):
    """Return the first n sentences of the article (as a list)."""
    return split_sentences(text, language)[:n]


def lead3(text, language):
    return lead_n(text, language, 3)


def textrank(text, language, n=3):
    """
    Return the n most central sentences, in the order they appear in the article.
    1. split into sentences, 2. TF-IDF vector per sentence, 3. cosine similarity
    between every pair, 4. PageRank on the similarity graph, 5. keep the n best,
    back in article order.
    """
    sentences = split_sentences(text, language)
    if len(sentences) <= n:
        return sentences  # nothing to choose, keep all of them

    # Our own tokenize(): sklearn's default word rule breaks Bengali words apart.
    vectorizer = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
    vectors = vectorizer.fit_transform(sentences)

    similarity = cosine_similarity(vectors)
    for i in range(len(sentences)):
        similarity[i][i] = 0  # a sentence should not "vote" for itself

    graph = nx.from_numpy_array(similarity)
    scores = nx.pagerank(graph, weight="weight")

    best = sorted(scores, key=lambda i: scores[i], reverse=True)[:n]
    return [sentences[i] for i in sorted(best)]
