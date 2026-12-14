# Text Summarization using NLP and ML

University project comparing **extractive baselines** (Lead-3, TextRank) with a
**fine-tuned multilingual transformer** (mT5-small) for English and Bengali
news summarization, using subsets of the
[XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum) dataset.

**[Run the demo in Colab](https://colab.research.google.com/github/Subhradip-Patra/Text-Summarization-/blob/main/notebooks/04_demo_colab.ipynb)**
(paste an English or Bengali article and compare mT5-small, Lead-3 and TextRank; see [Demo (Colab)](#demo-colab)).

## Folder layout

| Folder | What goes there |
|---|---|
| `data/raw/` | XL-Sum data as downloaded (not in git) |
| `data/processed/` | The cleaned subsets we actually use (not in git) |
| `src/` | Reusable Python code: data loading, baselines, evaluation, training helpers |
| `notebooks/` | Step-by-step notebooks; `03_finetune_mt5_colab.ipynb` runs on a Colab/Kaggle GPU, `04_demo_colab.ipynb` starts the demo |
| `demo/` | Gradio web demo (mT5-small next to Lead-3 and TextRank); see `demo/README.md` |
| `results/scores/` | ROUGE score tables (CSV) |
| `results/summaries/` | Example summaries produced by each method |
| `results/checkpoints/` | Saved model weights (not in git, too large) |

## Setup (local, for data and baselines)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

`requirements.txt` is kept light (no torch or GPU packages). GPU training runs on
Google Colab or Kaggle, which install `requirements-colab.txt`:

```bash
!pip install -q -r requirements-colab.txt
```

## Fine-tuning mT5 on Colab

1. `git push` the latest code, then open
   [`notebooks/03_finetune_mt5_colab.ipynb` in Colab](https://colab.research.google.com/github/Subhradip-Patra/Text-Summarization-/blob/main/notebooks/03_finetune_mt5_colab.ipynb).
2. Choose a T4 GPU runtime and run the cells in order. Checkpoints and the final model
   are saved to Google Drive (`MyDrive/text-summarization/`).
3. After a disconnect: *Runtime > Run all* (skip the smoke test); training resumes from the last checkpoint.
4. Download the results from `MyDrive/text-summarization/results/` into `results/summaries/` and `results/scores/`.

Edits made in Colab are not pushed back: change the code on the PC, `git push`, then re-run Step 3 in Colab.

## Demo (Colab)

Model: [Sub71/songkhep-mt5-small](https://huggingface.co/Sub71/songkhep-mt5-small).
The demo runs from Colab, not a Hugging Face Space (Spaces need a paid plan for Gradio apps).

1. Open [`notebooks/04_demo_colab.ipynb` in Colab](https://colab.research.google.com/github/Subhradip-Patra/Text-Summarization-/blob/main/notebooks/04_demo_colab.ipynb).
   T4 GPU recommended; CPU works.
2. Run the cells in order, about 5 minutes before you need the demo.
3. Share the `https://....gradio.live` link from the last cell. It works only while that cell is running.

To run it on your own computer: see `demo/README.md`.

## Notes

Decisions, settings and results are logged in [NOTES.md](NOTES.md).
