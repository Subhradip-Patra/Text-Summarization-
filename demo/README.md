---
title: Songkhep
emoji: 📰
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
license: cc-by-nc-sa-4.0
---

# Songkhep: English and Bengali news summarization

*Songkhep* (সংক্ষেপ) is Bengali for "summary".

Paste a news article in English or Bengali and get three summaries side by side:

- **mT5-small (fine-tuned)**: Google's multilingual T5 model, fine-tuned by us on
  1,600 English + 1,600 Bengali BBC articles. It writes its own sentences (abstractive).
- **Lead-3**: the first 3 sentences of the article.
- **TextRank**: the 3 most "central" sentences (TF-IDF similarity + PageRank).

Lead-3 and TextRank copy sentences from the article (extractive). The demo uses the same
settings as our test-set evaluation: the article is cut at 512 tokens, beam search with
4 beams, length penalty 1.5, at most 128 summary tokens, no repeated 3-grams.

**mT5 summaries may contain factual errors.** In our human evaluation, raters judged most
mT5 summaries unfaithful (see the report in the GitHub repository).

University project: comparing extractive baselines with a fine-tuned multilingual transformer.

- Code, results and report: https://github.com/Subhradip-Patra/Text-Summarization-
- Model: https://huggingface.co/Sub71/songkhep-mt5-small

## Data

The model was trained on a subset of **XL-Sum** (BBC news articles with one-sentence summaries
in 44 languages): https://huggingface.co/datasets/csebuetnlp/xlsum

Hasan et al. (2021), "XL-Sum: Large-Scale Multilingual Abstractive Summarization for 44 Languages",
Findings of ACL-IJCNLP 2021. XL-Sum is released under CC BY-NC-SA 4.0 (non-commercial).
The two example articles in this demo are from the XL-Sum test split.
