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

`requirements.txt` is kept light (no torch or GPU packages).

GPU training is done on Google Colab or Kaggle, not locally. In the training
notebook, install the heavy packages with:

```bash
!pip install -q -r requirements-colab.txt
```

## Running the mT5 fine-tuning on Colab

1. Push the latest code from the PC: `git push`.
2. Open the notebook straight from GitHub:
   <https://colab.research.google.com/github/Subhradip-Patra/Text-Summarization-/blob/main/notebooks/03_finetune_mt5_colab.ipynb>
3. *Runtime > Change runtime type > T4 GPU*, then run the cells in order.
   The notebook clones this repository, rebuilds the data, and saves checkpoints
   and the final model to Google Drive (`MyDrive/text-summarization/`).
4. If Colab disconnects: *Runtime > Run all* again (skip the smoke test);
   training continues from the last checkpoint on Drive.
5. Download the result files from `MyDrive/text-summarization/results/` into
   `results/summaries/` and `results/scores/` on the PC.

The notebook's own edits are not saved back to GitHub automatically; change the
code on the PC and `git push`, then `git pull` (re-run Step 3) in Colab.

## Demo (runs on Colab)

The fine-tuned model is on the Hugging Face Hub:
[Sub71/songkhep-mt5-small](https://huggingface.co/Sub71/songkhep-mt5-small).
The web demo in `demo/` is started from Colab, not from a Hugging Face Space
(Spaces now need a paid plan for Gradio apps):

1. Open <https://colab.research.google.com/github/Subhradip-Patra/Text-Summarization-/blob/main/notebooks/04_demo_colab.ipynb>
   (a T4 GPU runtime is faster; a CPU runtime also works).
2. Run the cells in order, about 5 minutes before you need the demo.
3. Share the `https://....gradio.live` link the last cell prints. It works only while
   that cell is running.

To run it on your own computer instead: see `demo/README.md`.

## Notes

Decisions, settings and results are logged in [NOTES.md](NOTES.md).
