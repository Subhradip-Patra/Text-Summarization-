# Text Summarization using NLP and ML

University project comparing **extractive baselines** (Lead-3, TextRank) with a
**fine-tuned multilingual transformer** (mT5-small) for English and Bengali
news summarization, using subsets of the
[XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum) dataset.

## Folder layout

| Folder | What goes there |
|---|---|
| `data/raw/` | XL-Sum data as downloaded (not in git) |
| `data/processed/` | The cleaned subsets we actually use (not in git) |
| `src/` | Reusable Python code: data loading, baselines, evaluation, training helpers |
| `notebooks/` | Step-by-step notebooks; `03_finetune_mt5_colab.ipynb` runs on a Colab/Kaggle GPU |
| `results/scores/` | ROUGE score tables (CSV) |
| `results/summaries/` | Example summaries produced by each method |
| `results/checkpoints/` | Saved model weights (not in git, too large) |

## Setup (local, for data and baselines)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

`requirements.txt` is kept light (no torch or GPU packages).

GPU training is done on Google Colab or Kaggle, not locally. In the training
notebook, install the heavy packages with:

```bash
!pip install -q -r requirements-colab.txt
```

## Notes

Decisions, settings and results are logged in [NOTES.md](NOTES.md).
