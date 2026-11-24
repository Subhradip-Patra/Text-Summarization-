"""
Small text helpers shared by the baselines and the evaluation.

Why this file exists:
    Both baselines.py (Lead-3, TextRank) and evaluate.py (ROUGE) need to
    split text into words and into sentences. Keeping these two functions
    in one place means every part of the project does it the same way.

Why we do not use the usual tools as they are:
    - The default ROUGE tokenizer keeps only the letters a-z and digits
      0-9, so a Bengali text becomes an EMPTY list of words (score 0).
    - Python's regex "\\w" does not count Bengali vowel signs (like া ি ু)
      as part of a word, so it cuts Bengali words into pieces.
    - NLTK's sentence splitter does not know the Bengali full stop "।".
"""

import re
import unicodedata

import nltk


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------

def tokenize(text):
    """
    Split a text into a list of lowercase words. Works for English and Bengali.

    Every character has a Unicode "category". We keep a character if its
    category starts with:
        L = letter            (a, b, ক, খ ...)
        M = mark              (Bengali vowel signs া ি ু and the virama ্)
        N = number            (0-9 and Bengali digits ০-৯)
    Every other character (punctuation, quotes, "।" ...) becomes a space.
    Then we split on spaces.

    Example: 'মুসলিমকে, "আটক"।'  ->  ['মুসলিমকে', 'আটক']
    """
    # NFC makes identical-looking letters use the same code points
    # (our data is already NFC; model outputs may not be).
    text = unicodedata.normalize("NFC", text).lower()
    kept = []
    for ch in text:
        if unicodedata.category(ch)[0] in ("L", "M", "N"):
            kept.append(ch)
        else:
            kept.append(" ")
    return "".join(kept).split()


class MultilingualTokenizer:
    """
    Wrapper so the rouge-score library can use our tokenize() function.
    rouge-score expects an object with a .tokenize(text) method.
    """

    def tokenize(self, text):
        return tokenize(text)


# ---------------------------------------------------------------------------
# Sentences
# ---------------------------------------------------------------------------

# Bengali: a sentence ends with "।", "?" or "!" (optionally followed by a
# closing quote mark) and then a space. The "(?<=...)" parts mean "split
# at the space, but only if it comes right after these characters", so the
# punctuation stays at the end of its sentence.
# We do NOT split on "." in Bengali: there it is mostly used in
# abbreviations and decimal numbers.
BENGALI_SENTENCE_END = re.compile(r"(?<=[।?!])\s+|(?<=[।?!][\"'”’])\s+")


def split_sentences(text, language):
    """
    Split an article into a list of sentences.

    English: NLTK's trained splitter (knows "Mr." or "U.S." do not end a
             sentence). Needs a one-time  nltk.download("punkt_tab").
    Bengali: the simple rule above.
    """
    if language == "english":
        sentences = nltk.sent_tokenize(text, language="english")
    elif language == "bengali":
        sentences = BENGALI_SENTENCE_END.split(text)
    else:
        raise ValueError(f"Unknown language: {language}")
    # Remove spaces at the ends and drop empty pieces.
    return [s.strip() for s in sentences if s.strip()]
