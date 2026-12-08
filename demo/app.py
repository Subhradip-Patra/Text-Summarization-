"""
Songkhep: a demo of our English + Bengali news summarizers (Gradio app).

Run it from Google Colab (notebooks/04_demo_colab.ipynb) with:
    python demo/app.py --share     (prints a temporary public link)
or on your own computer with:  python demo/app.py   (then open http://127.0.0.1:7860)
Paste a news article, press "Summarize", and see three summaries:
    mT5-small : our fine-tuned model (writes new sentences, "abstractive")
    Lead-3    : the first 3 sentences of the article
    TextRank  : the 3 most "central" sentences of the article
Lead-3 and TextRank copy sentences ("extractive"); see baselines.py.

The model is loaded from the Hugging Face Hub. Every setting below is the
SAME as in the test-set evaluation (src/train_mt5.py, generate_summaries),
so the demo gives the same summary for a test article as our results files.
"""

import json
import os
import re
import unicodedata

import gradio as gr
import nltk
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from baselines import lead3, textrank

# ---------------------------------------------------------------------------
# Settings, copied from src/train_mt5.py (see NOTES.md, mT5 training settings)
# ---------------------------------------------------------------------------

# Our fine-tuned model (best epoch 4). MODEL_ID can be changed for testing.
MODEL_ID = os.environ.get("MODEL_ID", "Sub71/songkhep-mt5-small")

MAX_ARTICLE_TOKENS = 512    # longer articles are cut, exactly as in training/testing
MAX_SUMMARY_TOKENS = 128    # longest summary the model may write
NUM_BEAMS = 4               # beam search: keep the 4 best partial summaries
NO_REPEAT_NGRAM_SIZE = 3    # never repeat the same 3 tokens in a row
LENGTH_PENALTY = 1.5        # >1 favours longer summaries; chosen on validation
# No prefix (like "summarize: ") is added: the model was trained on the plain article.

WARNING = ("⚠️ **mT5 summaries may contain factual errors.** In our human evaluation, "
           "raters judged most mT5 summaries unfaithful (see report).")

BENGALI_LETTER = re.compile(r"[ঀ-৿]")  # the Unicode block for Bengali (as in src/train_mt5.py)
LATIN_LETTER = re.compile(r"[A-Za-z]")


# ---------------------------------------------------------------------------
# Load everything once, when the app starts
# ---------------------------------------------------------------------------

nltk.download("punkt_tab", quiet=True)  # English sentence splitter for Lead-3/TextRank

# Loaded exactly as in the notebook (Steps 9-10): a plain from_pretrained with no
# extra options, with the same transformers version (5.24.1). That way the saved,
# separate lm_head is loaded, even though the config says tie_word_embeddings=true
# (the transformers 5.x quirk, NOTES.md 2026-11-27). check_output_layer() below
# makes sure of it.
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
model.eval()  # switch off training-only behaviour (dropout)

# Use the GPU if there is one (e.g. a Colab T4: faster, and the test summaries were
# also made on a GPU); otherwise the CPU. Same rule as notebook 03, Steps 9-10.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(DEVICE)
print(f"Using device: {DEVICE}")


def check_output_layer(model):
    """
    Copied from src/train_mt5.py. Stop if the output layer (lm_head) is tied
    to the input embeddings (shared). transformers 5.x marks mT5 as "tied",
    but real mT5 has a separate lm_head; tying would lose the trained one.
    """
    output_weight = model.lm_head.weight
    input_weight = model.shared.weight
    assert output_weight is not input_weight, "lm_head is tied to shared (same tensor)"
    assert not torch.equal(output_weight, input_weight), "lm_head has the same values as shared"
    print("output layer OK (separate lm_head)")


# If the check fails, the app still starts, but shows this error and writes no
# summaries: a model without its trained output layer would give nonsense.
MODEL_ERROR = None
try:
    check_output_layer(model)
except AssertionError as problem:
    MODEL_ERROR = (f"❌ **The model did not load correctly ({problem}).** "
                   "Its trained output layer (lm_head) was lost, so no summaries are made. "
                   "Check that transformers is version 5.24.1 (requirements.txt).")
    print(f"ERROR: model check failed ({problem}); no summaries will be made.")

# Two test-set articles (the first one of each language in our test sample).
with open(os.path.join(os.path.dirname(__file__), "examples.json"), encoding="utf-8") as f:
    EXAMPLES = json.load(f)


# ---------------------------------------------------------------------------
# Summarizing
# ---------------------------------------------------------------------------

def detect_language(text):
    """English or Bengali? Whichever alphabet has more letters in the text."""
    n_bengali = len(BENGALI_LETTER.findall(text))
    n_latin = len(LATIN_LETTER.findall(text))
    return "bengali" if n_bengali > n_latin else "english"


def mt5_summary(text):
    """
    Our fine-tuned mT5-small writes one summary.
    Same steps and settings as generate_summaries() in src/train_mt5.py.
    """
    inputs = tokenizer([text], max_length=MAX_ARTICLE_TOKENS, truncation=True,
                       padding=True, return_tensors="pt").to(DEVICE)  # same device as the model
    with torch.no_grad():  # no learning here, so no gradients needed
        output_ids = model.generate(
            **inputs,
            num_beams=NUM_BEAMS,
            max_new_tokens=MAX_SUMMARY_TOKENS,
            no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
            length_penalty=LENGTH_PENALTY,
            use_cache=True,  # speed only: the model's config.json says use_cache=false; decoding settings unchanged
        )
    # Token IDs -> text. skip_special_tokens removes <pad>, </s> etc.
    return tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()


def summarize(text):
    """Called by the "Summarize" button. Returns (info line, mT5, Lead-3, TextRank)."""
    if MODEL_ERROR:  # broken model: show the error instead of any summary
        return MODEL_ERROR, "", "", ""
    # Same cleaning as our data (src/data_utils.py, clean_text): NFC + strip.
    text = unicodedata.normalize("NFC", text or "").strip()
    if not text:
        return "Please paste an article first.", "", "", ""

    language = detect_language(text)
    # How much of the article mT5 can read (it stops after 512 tokens).
    n_tokens = len(tokenizer(text).input_ids)
    if n_tokens > MAX_ARTICLE_TOKENS:
        read = f"the article has {n_tokens} tokens; mT5 read only the first {MAX_ARTICLE_TOKENS}"
    else:
        read = f"the article has {n_tokens} tokens; mT5 read all of it"
    info = f"Detected language: **{language.capitalize()}** · {read}."

    # One sentence per line for the extractive methods.
    return (info,
            mt5_summary(text),
            "\n".join(lead3(text, language)),
            "\n".join(textrank(text, language)))


# ---------------------------------------------------------------------------
# The web page
# ---------------------------------------------------------------------------

with gr.Blocks(title="Songkhep") as demo:
    gr.Markdown(
        "# Songkhep: English and Bengali news summarization\n"
        "Paste a news article in **English** or **Bengali** and press **Summarize**. "
        "You get the summary of our fine-tuned **mT5-small** model, and for comparison two "
        "simple methods that copy sentences from the article: **Lead-3** (the first 3 sentences) "
        "and **TextRank** (the 3 most central sentences). University project; trained on "
        "1,600 English + 1,600 Bengali BBC articles from XL-Sum.")
    gr.Markdown(WARNING)
    if MODEL_ERROR:
        gr.Markdown(MODEL_ERROR)  # shown at the top of the page, before anyone clicks

    article = gr.Textbox(label="Article", lines=12, placeholder="Paste a news article here...")
    button = gr.Button("Summarize", variant="primary")

    info = gr.Markdown()
    mt5_box = gr.Textbox(label="mT5-small (fine-tuned, writes its own sentences)", lines=3)
    with gr.Row():  # the two baselines side by side
        lead3_box = gr.Textbox(label="Lead-3 (first 3 sentences)", lines=8)
        textrank_box = gr.Textbox(label="TextRank (3 most central sentences)", lines=8)

    gr.Examples(
        examples=[[ex["text"]] for ex in EXAMPLES],
        example_labels=[f"{ex['language'].capitalize()}: {ex['title']}" for ex in EXAMPLES],
        inputs=[article],
        label="Examples from our test set (BBC articles from XL-Sum)",
    )

    button.click(summarize, inputs=[article],
                 outputs=[info, mt5_box, lead3_box, textrank_box])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Songkhep summarization demo")
    # --share: Gradio also gives a temporary public link (needed on Colab).
    parser.add_argument("--share", action="store_true", help="create a public gradio.live link")
    args = parser.parse_args()
    if args.share:
        demo.launch(share=True)
    else:
        demo.launch()  # exactly as before
