"""
Human evaluation kit: people judge mT5-small and Lead-3 summaries "blind".

Why: ROUGE only counts shared words. It cannot tell if a summary invents
facts (see Limitations in NOTES.md) or reads badly. People can.

The method in simple words:
    1. "make": for 20 random test articles per language (seed 42), a rater
       sees the article and two summaries, A and B. One is from mT5-small,
       the other from Lead-3 (the article's first 3 sentences; the same
       baseline as the main ROUGE comparison and the significance test).
       For each article a coin flip decides which method is A.
       The article text shown is exactly what mT5 received as input: mT5
       reads at most 512 tokens, so longer articles were cut (on average
       ~320 English / ~180 Bengali words are kept). We cut the article in
       the same way, so the rater judges the summary against the same text
       the model had. (If the cut falls inside a word, the shown text can
       differ from the model input in that last word only.)
       This is "blind" rating: the rater does not know which method wrote
       which summary, so their opinion of a method cannot affect the scores.
       The answer (A/B -> method) is kept in a separate key file that raters
       must not see.
    2. Each rater scores every summary on 3 criteria, 1 = poor, 2 = okay, 3 = good:
         faithfulness : says only things the article supports (no invented facts)
         fluency      : reads like correct, natural language
         main point   : captures what the article is mainly about
    3. "score": the filled files are read, the key turns A/B back into method
       names ("un-blinding"), and we report the average score per method,
       language and criterion.

    Inter-rater agreement (kappa): do the raters give the same scores?
    Raw "% same score" is misleading, because two raters who pick at random
    from 1/2/3 would still agree about 1 time in 3. Kappa corrects for that:
        kappa = (agreement seen - agreement expected by chance)
                / (1 - agreement expected by chance)
    1 = perfect agreement, 0 = no better than chance, below 0 = worse.
    Rough guide: 0.2-0.4 fair, 0.4-0.6 moderate, above 0.6 substantial.
    Cohen's kappa is for exactly 2 raters; Fleiss' kappa is the same idea
    for 3 or more. Every rated summary (20 articles x 2 summaries = 40 per
    language) is one item. This kappa treats 1/2/3 as separate categories
    (it does not give partial credit when raters differ by only 1).

How to run (from the project folder):
    python -m src.human_eval make
        -> results/human_eval/human_eval_{language}.xlsx   (give to raters)
           results/human_eval/key_DO_NOT_SHARE.csv          (keep for yourself)
    Each rater fills in a copy of the file for their language and saves it as
        results/human_eval/filled/{language}_{rater name}.xlsx
        e.g. results/human_eval/filled/bengali_rina.xlsx
    python -m src.human_eval score
        -> results/scores/human_eval.csv
"""

import glob
import os
import random
import sys

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from sklearn.metrics import cohen_kappa_score

from src.baselines import summaries_path
from src.data_utils import LANGUAGES, load_jsonl, load_sample

N_ARTICLES = 20          # articles per language
SEED = 42
METHODS = ["mt5small", "lead3"]

# Same as src/train_mt5.py. (We cannot import them from there on the local PC:
# that file needs torch, which is only installed on Colab.)
MODEL_NAME = "google/mt5-small"
MAX_ARTICLE_TOKENS = 512
CRITERIA = ["faithfulness", "fluency", "main_point"]
SCORES = [1, 2, 3]

HUMAN_EVAL_DIR = os.path.join("results", "human_eval")
FILLED_DIR = os.path.join(HUMAN_EVAL_DIR, "filled")
KEY_PATH = os.path.join(HUMAN_EVAL_DIR, "key_DO_NOT_SHARE.csv")
OUTPUT_PATH = os.path.join("results", "scores", "human_eval.csv")

# The columns the rater fills in, e.g. "A_faithfulness", ..., "B_main_point".
RATING_COLUMNS = [f"{s}_{c}" for s in ["A", "B"] for c in CRITERIA]

INSTRUCTIONS = [
    "Thank you for helping! This takes about 40-60 minutes (20 articles); you can save and continue later.",
    "",
    "On the 'Ratings' sheet, each row is one news article and two summaries of it, called A and B.",
    "They were made by two different computer methods. Which method is A or B changes from row",
    "to row, on purpose.",
    "",
    "The article text shown is exactly the text the summaries were made from. Long articles were",
    "cut before the computer read them; '[...]' at the end means the rest was not given to it,",
    "so please judge the summaries only against the text you see.",
    "",
    "Please give each summary a score from 1 to 3 for each of these three questions:",
    "",
    "FAITHFULNESS - Is everything in the summary true according to the article?",
    "   3 = good: everything is supported by the article",
    "   2 = okay: a small detail is not in the article, or slightly wrong",
    "   1 = poor: it states something false or made up (e.g. a wrong name, place or number)",
    "   If the summary says something the shown text does not mention, count it as not supported",
    "   (even if you happen to know it is true).",
    "",
    "FLUENCY - Does the summary read well, ignoring whether it is true?",
    "   3 = good: correct and natural, like a person wrote it",
    "   2 = okay: understandable, but with some odd wording or small errors",
    "   1 = poor: hard to understand, broken sentences",
    "",
    "MAIN POINT - Does the summary tell you what the article is mainly about?",
    "   3 = good: yes, the main point is there",
    "   2 = okay: partly, or it focuses on a side detail",
    "   1 = poor: no, it misses the main point",
    "",
    "Rules:",
    " - Judge A and B separately. Both can get the same score.",
    " - Only type 1, 2 or 3 in the yellow columns. Do not change any other cell.",
    " - Do not discuss your scores with other raters until everyone has finished.",
    " - The 'comment' column is optional.",
    " - Save the file as  {language}_{your name}.xlsx  and send it back.",
]


# ---------------------------------------------------------------------------
# "make": build the rating sheets and the key
# ---------------------------------------------------------------------------

def load_mt5_tokenizer():
    """
    The mT5 tokenizer, the same one used for training and test summaries.
    Imported here (not at the top) so that "score" does not need transformers.
    Only the tokenizer is used; torch is not needed for it.
    """
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def model_input_text(tokenizer, text):
    """
    The part of the article that mT5 actually received as input.

    We tokenize the article exactly as in src/train_mt5.py (cut at
    MAX_ARTICLE_TOKENS). offset_mapping tells, for every kept token, where
    it starts and ends in the original text; we cut the original text where
    the last kept token ends. This keeps the article's own characters.
    """
    encoded = tokenizer(text, max_length=MAX_ARTICLE_TOKENS, truncation=True,
                        return_offsets_mapping=True)
    end = max(stop for start, stop in encoded["offset_mapping"])
    if end >= len(text.rstrip()):
        return text  # short article: nothing was cut
    return text[:end] + " [...]"  # [...] tells the rater the article continued


def build_items(language, tokenizer):
    """
    Pick N_ARTICLES random test articles and shuffle A/B for each.
    Returns (rows for the rating sheet, rows for the key).
    """
    articles = {ex["id"]: ex for ex in load_sample(language, "test")}
    # summaries_by_method["mt5small"][article id] = that method's summary
    # " ".join(text.split()) puts every summary on one line: Lead-3 is saved with
    # one sentence per line, which would make it easy to recognise in the sheet.
    summaries_by_method = {
        m: {r["id"]: " ".join(r["prediction"].split())
            for r in load_jsonl(summaries_path(m, language))}
        for m in METHODS
    }

    rng = random.Random(SEED)  # same seed -> same articles and A/B order every time
    ids = rng.sample(sorted(articles), N_ARTICLES)

    sheet_rows, key_rows = [], []
    for item, article_id in enumerate(ids, start=1):
        order = METHODS[:]
        rng.shuffle(order)  # the coin flip: order[0] becomes A, order[1] becomes B
        sheet_rows.append({
            "item": item,
            "article_text": model_input_text(tokenizer, articles[article_id]["text"]),
            "summary_A": summaries_by_method[order[0]][article_id],
            "summary_B": summaries_by_method[order[1]][article_id],
            **{col: None for col in RATING_COLUMNS},  # empty: the rater fills these in
            "comment": None,
        })
        key_rows.append({"language": language, "item": item, "article_id": article_id,
                         "A": order[0], "B": order[1]})
    return sheet_rows, key_rows


def write_workbook(sheet_rows, language):
    """Save the Instructions sheet and the Ratings sheet in one Excel file."""
    path = os.path.join(HUMAN_EVAL_DIR, f"human_eval_{language}.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        lines = [line.replace("{language}", language) for line in INSTRUCTIONS]
        pd.DataFrame({"Instructions": lines}).to_excel(writer, sheet_name="Instructions", index=False)
        pd.DataFrame(sheet_rows).to_excel(writer, sheet_name="Ratings", index=False)

        # Layout only (nothing here changes the data): wide text columns with
        # line wrapping, yellow rating columns, and only 1/2/3 allowed in them.
        writer.sheets["Instructions"].column_dimensions["A"].width = 110
        sheet = writer.sheets["Ratings"]
        widths = {"A": 6, "B": 80, "C": 45, "D": 45, "K": 30}
        for column, width in widths.items():
            sheet.column_dimensions[column].width = width
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        for column in "EFGHIJ":  # the 6 rating columns
            sheet.column_dimensions[column].width = 14
            for cell in sheet[column][1:]:
                cell.fill = PatternFill(fill_type="solid", fgColor="FFF2CC")  # light yellow
        only_1_2_3 = DataValidation(type="whole", operator="between", formula1="1", formula2="3",
                                    error="Please type 1, 2 or 3.", showErrorMessage=True)
        sheet.add_data_validation(only_1_2_3)
        only_1_2_3.add(f"E2:J{len(sheet_rows) + 1}")
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        sheet.freeze_panes = "B2"  # header row stays visible when scrolling
    print(f"Saved {path}")


def make():
    os.makedirs(FILLED_DIR, exist_ok=True)
    tokenizer = load_mt5_tokenizer()
    all_keys = []
    for language in LANGUAGES:
        sheet_rows, key_rows = build_items(language, tokenizer)
        write_workbook(sheet_rows, language)
        all_keys.extend(key_rows)
    pd.DataFrame(all_keys).to_csv(KEY_PATH, index=False)
    print(f"Saved {KEY_PATH}  (do not give this file to raters)")


# ---------------------------------------------------------------------------
# "score": un-blind the filled sheets and summarise
# ---------------------------------------------------------------------------

def read_filled_sheets():
    """
    Read every results/human_eval/filled/{language}_{rater}.xlsx into one long table:
    one row per (rater, language, item, A/B, criterion, score).
    """
    rows = []
    for path in sorted(glob.glob(os.path.join(FILLED_DIR, "*.xlsx"))):
        name = os.path.basename(path).replace(".xlsx", "")
        language, rater = name.split("_", 1)
        sheet = pd.read_excel(path, sheet_name="Ratings")
        # Stop if a score is missing or not 1/2/3, so a mistake is fixed instead of ignored.
        bad = ~sheet[RATING_COLUMNS].isin(SCORES)
        if bad.any().any():
            where = [f"item {sheet.loc[i, 'item']} {col}" for col in RATING_COLUMNS
                     for i in sheet.index[bad[col]]]
            raise ValueError(f"{path}: missing or invalid scores at {', '.join(where[:10])}")
        for _, r in sheet.iterrows():
            for col in RATING_COLUMNS:
                slot, criterion = col.split("_", 1)
                rows.append({"rater": rater, "language": language, "item": r["item"],
                             "slot": slot, "criterion": criterion, "score": int(r[col])})
    return pd.DataFrame(rows)


def fleiss_kappa(table):
    """
    Fleiss' kappa. table: one row per rated summary, one column per rater.
    For each summary: how many rater pairs gave the same score?
    Compared with how often pairs would agree by chance, given how often
    each score (1/2/3) is used overall.
    """
    n_raters = table.shape[1]
    # counts[i][s] = how many raters gave summary i the score s
    counts = pd.DataFrame({s: (table == s).sum(axis=1) for s in SCORES})
    agree_per_item = ((counts ** 2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    agreement_seen = agree_per_item.mean()
    share_of_each_score = counts.sum() / counts.values.sum()
    agreement_by_chance = (share_of_each_score ** 2).sum()
    if agreement_by_chance == 1:  # everyone always gave the same single score
        return float("nan")
    return (agreement_seen - agreement_by_chance) / (1 - agreement_by_chance)


def agreement(ratings):
    """Kappa for one language and criterion. ratings: long table of that subset."""
    # One row per rated summary (item + A/B), one column per rater.
    table = ratings.pivot_table(index=["item", "slot"], columns="rater", values="score")
    n_raters = table.shape[1]
    if n_raters < 2:
        return n_raters, "none (1 rater)", float("nan")
    if n_raters == 2:
        return n_raters, "cohen", cohen_kappa_score(table.iloc[:, 0], table.iloc[:, 1])
    return n_raters, "fleiss", fleiss_kappa(table)


def score():
    ratings = read_filled_sheets()
    if ratings.empty:
        print(f"No filled files found in {FILLED_DIR}")
        return None

    # Un-blind: look up which method was A and which was B for every item.
    key = pd.read_csv(KEY_PATH).melt(id_vars=["language", "item"], value_vars=["A", "B"],
                                     var_name="slot", value_name="method")
    ratings = ratings.merge(key, on=["language", "item", "slot"], how="left")
    assert ratings["method"].notna().all(), "some ratings do not match the key"

    results = []
    for (language, criterion), group in ratings.groupby(["language", "criterion"]):
        n_raters, kappa_type, kappa = agreement(group)
        for method, method_group in group.groupby("method"):
            results.append({
                "language": language, "criterion": criterion, "method": method,
                "mean_score": round(method_group["score"].mean(), 2),
                "n_ratings": len(method_group),
                "n_raters": n_raters, "kappa_type": kappa_type,
                "kappa": round(kappa, 2),  # same value for both methods (agreement on all 40 summaries)
            })

    table = pd.DataFrame(results)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    table.to_csv(OUTPUT_PATH, index=False)
    print(table.to_string(index=False))
    print(f"\nSaved to {OUTPUT_PATH}")
    return table


if __name__ == "__main__":
    commands = {"make": make, "score": score}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        print("Usage: python -m src.human_eval make   OR   python -m src.human_eval score")
        sys.exit(1)
    commands[sys.argv[1]]()
