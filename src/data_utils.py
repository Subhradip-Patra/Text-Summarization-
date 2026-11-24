"""
Load small samples of the XL-Sum dataset (English and Bengali).

Why this file exists:
    The full XL-Sum English data is hundreds of MB. We only need a small
    sample to start, so we read only small parts of it over the internet.
    The sample is then saved to data/processed/ so we never have to
    download it again.

How the sample is chosen:
    - validation and test: the FIRST N examples of the file (fast, and
      these look like typical XL-Sum data).
    - train: N examples taken from a few RANDOM chunks of the file. The
      block of unusually long articles at the start of each train file is
      skipped, so train looks like validation/test (see NOTES.md).

    The data is stored as Parquet, which is split into "chunks" (row groups)
    of 1,000 examples. We can download a single chunk without the rest.

How to run (from the project folder):
    python -m src.data_utils
"""

import json
import os
import random
import unicodedata

import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfFileSystem

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Hugging Face keeps an automatic Parquet copy of XL-Sum on a special branch
# called "refs/convert/parquet". In a web address the "/" in the branch name
# must be written as "%2F", which is why it looks odd here.
XLSUM_PARQUET = "hf://datasets/csebuetnlp/xlsum@refs%2Fconvert%2Fparquet"

LANGUAGES = ["english", "bengali"]

# How many examples to take from each official split, per language.
# To scale up later, just change these numbers.
SAMPLE_SIZES = {"train": 1600, "validation": 200, "test": 200}

# Train sample: how many random chunks to take it from.
# 1600 examples / 4 chunks = 400 examples from each chunk.
TRAIN_CHUNKS = 4

# RANDOM SEED = 42. A seed is the starting point for the random number
# generator. Using the same seed (42) means the "random" choice of chunks and
# examples is exactly the same every time the code runs, so anyone can
# rebuild the identical sample. 42 is just a common, arbitrary choice.
RANDOM_SEED = 42

# The start of each TRAIN split is a block of unusually long articles
# (1.5-2x longer than the rest of the data, with longer summaries too).
# We skip these chunks so the train sample looks like validation/test.
# Found by checking the size of every chunk (see NOTES.md, 2026-11-24):
#   English: chunks 0-27 of the first train file (~9% of English train)
#   Bengali: chunks 0-1  of the first train file (~25% of Bengali train)
SKIP_FIRST_TRAIN_CHUNKS = {"english": 28, "bengali": 2}

# The columns we keep from each example.
COLUMNS = ["id", "url", "title", "text", "summary"]

# Where the samples are saved.
PROCESSED_DIR = os.path.join("data", "processed")


# ---------------------------------------------------------------------------
# Step 2: open the data as a stream
# ---------------------------------------------------------------------------

def stream_xlsum(language, split):
    """Open one language + split of XL-Sum as a stream (nothing is downloaded yet)."""
    files = f"{XLSUM_PARQUET}/{language}/{split}/*.parquet"
    # streaming=True means: read examples one by one when we ask for them,
    # instead of downloading the whole file first.
    return load_dataset("parquet", data_files={split: files}, split=split, streaming=True)


# ---------------------------------------------------------------------------
# Step 4: light cleaning
# ---------------------------------------------------------------------------

def clean_text(text):
    """Remove extra spaces at the ends and put Unicode letters in one standard form (NFC)."""
    # NFC matters for Bengali: the same letter can be stored in two ways that
    # look identical. NFC turns both into one form, so ROUGE matches them.
    return unicodedata.normalize("NFC", text).strip()


def clean_example(example):
    """Clean one example. Returns None if the article or summary is empty."""
    cleaned = {col: clean_text(example[col]) for col in COLUMNS}
    if cleaned["text"] == "" or cleaned["summary"] == "":
        return None
    return cleaned


# ---------------------------------------------------------------------------
# Step 3: take the first N examples
# ---------------------------------------------------------------------------

def take_sample(language, split, n):
    """Read examples from the stream until we have n clean ones, then stop."""
    rows = []
    for example in stream_xlsum(language, split):
        cleaned = clean_example(example)
        if cleaned is not None:
            rows.append(cleaned)
        if len(rows) == n:
            break  # stop reading: the rest of the file is never downloaded
    return rows


def take_random_chunk_sample(language, split, n, n_chunks=TRAIN_CHUNKS, seed=RANDOM_SEED):
    """Take n examples spread over n_chunks randomly chosen chunks of the file.

    Used for the train split, whose first chunks are not typical.
    Only the chosen chunks are downloaded, not the whole file.
    """
    rng = random.Random(seed)  # random generator with a fixed seed (42)
    per_chunk = n // n_chunks  # e.g. 1600 // 4 = 400

    # 1. Find the Parquet file(s) for this language and split.
    #    (English train is stored as 2 files, Bengali train as 1.)
    fs = HfFileSystem()
    folder = XLSUM_PARQUET.replace("hf://", "") + f"/{language}/{split}"
    files = sorted(fs.glob(folder + "/*.parquet"))

    # 2. List every chunk in those files. This reads only the small
    #    "table of contents" at the end of each file, not the data.
    #    We skip:
    #    - the block of long articles at the start of the first file
    #      (see SKIP_FIRST_TRAIN_CHUNKS above), and
    #    - chunks with fewer than per_chunk examples (e.g. the last chunk
    #      of a file can be small).
    skip = SKIP_FIRST_TRAIN_CHUNKS.get(language, 0)
    all_chunks = []
    for file in files:
        info = pq.ParquetFile(fs.open(file)).metadata
        for chunk in range(info.num_row_groups):
            in_long_block = (file == files[0] and chunk < skip)
            big_enough = info.row_group(chunk).num_rows >= per_chunk
            if big_enough and not in_long_block:
                all_chunks.append((file, chunk))

    # 3. Pick n_chunks of them at random (always the same ones, thanks to the seed).
    chosen = sorted(rng.sample(all_chunks, n_chunks))

    # 4. Download each chosen chunk and pick per_chunk random examples from it.
    rows = []
    for file, chunk in chosen:
        print(f"  reading chunk {chunk} of {file.split('/')[-1]}")
        examples = pq.ParquetFile(fs.open(file)).read_row_group(chunk, columns=COLUMNS).to_pylist()
        cleaned = [c for c in (clean_example(e) for e in examples) if c is not None]
        rows.extend(rng.sample(cleaned, per_chunk))
    return rows


# ---------------------------------------------------------------------------
# Step 5: save and load JSONL files (one example per line)
# ---------------------------------------------------------------------------

def sample_path(language, split):
    """File path for one sample, e.g. data/processed/bengali_test.jsonl"""
    return os.path.join(PROCESSED_DIR, f"{language}_{split}.jsonl")


def save_jsonl(rows, path):
    """Write a list of examples to a JSONL file."""
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            # ensure_ascii=False keeps Bengali letters readable in the file
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path):
    """Read a JSONL file back into a list of examples (dictionaries)."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_sample(language, split):
    """Load a saved sample, e.g. load_sample("bengali", "test")."""
    return load_jsonl(sample_path(language, split))


# ---------------------------------------------------------------------------
# Step 6: build everything and run basic checks
# ---------------------------------------------------------------------------

def build_samples():
    """Download (stream) and save every language + split that is not saved yet."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    for language in LANGUAGES:
        for split, n in SAMPLE_SIZES.items():
            path = sample_path(language, split)
            if os.path.exists(path):
                print(f"Already saved, skipping: {path}")
                continue
            if split == "train":
                print(f"Taking {n} {language} {split} examples from {TRAIN_CHUNKS} random chunks...")
                rows = take_random_chunk_sample(language, split, n)
            else:
                print(f"Streaming the first {n} {language} {split} examples...")
                rows = take_sample(language, split, n)
            save_jsonl(rows, path)
            print(f"  saved {len(rows)} examples to {path}")


def average_words(texts):
    """Average number of words (split on spaces) in a list of texts."""
    return sum(len(t.split()) for t in texts) / len(texts)


def check_samples():
    """Print simple checks so we can see the samples look right."""
    for language in LANGUAGES:
        seen_ids = set()
        for split in SAMPLE_SIZES:
            rows = load_sample(language, split)
            ids = [r["id"] for r in rows]
            # IDs repeated inside this split, or already seen in another split
            repeats = len(ids) - len(set(ids)) + len(seen_ids & set(ids))
            seen_ids.update(ids)
            empty = sum(1 for r in rows if not r["text"] or not r["summary"])
            print(
                f"{language:8} {split:10} n={len(rows):5}  "
                f"avg article words={average_words([r['text'] for r in rows]):6.1f}  "
                f"avg summary words={average_words([r['summary'] for r in rows]):5.1f}  "
                f"empty={empty}  repeated ids={repeats}"
            )


if __name__ == "__main__":
    build_samples()
    check_samples()
