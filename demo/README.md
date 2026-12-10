# Songkhep: English and Bengali news summarization

*Songkhep* (সংক্ষেপ) is Bengali for "summary". University project: comparing extractive
baselines with a fine-tuned multilingual transformer.

Paste an English or Bengali news article and get three summaries side by side:

- **mT5-small (fine-tuned)**: Google's multilingual T5, fine-tuned by us on 1,600 English +
  1,600 Bengali BBC articles. It writes its own sentences (abstractive).
- **Lead-3**: the first 3 sentences of the article (extractive).
- **TextRank**: the 3 most "central" sentences, by TF-IDF similarity + PageRank (extractive).

Settings match our test-set evaluation: article cut at 512 tokens, 4 beams, length penalty 1.5,
at most 128 summary tokens, no repeated 3-grams.

**mT5 summaries may contain factual errors.** In our human evaluation, raters judged most
mT5 summaries unfaithful (see the report in the GitHub repository).

## How to run it

**On Google Colab (for presentations):** open
[`notebooks/04_demo_colab.ipynb`](https://colab.research.google.com/github/Subhradip-Patra/Text-Summarization-/blob/main/notebooks/04_demo_colab.ipynb)
and run the cells in order. The last cell prints a temporary `https://....gradio.live` link
that works only while that cell is running.

**On your own computer** (CPU is enough), from the project folder:

```bash
pip install -r demo/requirements.txt
python demo/app.py
```

Then open http://127.0.0.1:7860 (add `--share` for a temporary public link).
The model (1.2 GB) is downloaded from the Hugging Face Hub the first time.
There is no Hugging Face Space: Spaces need a paid plan for Gradio apps.

- Code, results and report: https://github.com/Subhradip-Patra/Text-Summarization-
- Model: https://huggingface.co/Sub71/songkhep-mt5-small

## Data

The model was trained on a subset of **XL-Sum** (BBC news articles with one-sentence summaries
in 44 languages): https://huggingface.co/datasets/csebuetnlp/xlsum

Hasan et al. (2021), "XL-Sum: Large-Scale Multilingual Abstractive Summarization for 44 Languages",
Findings of ACL-IJCNLP 2021. XL-Sum is released under CC BY-NC-SA 4.0 (non-commercial).
The two example articles in this demo are from the XL-Sum test split, so this demo
is shared under the same licence, CC BY-NC-SA 4.0.
