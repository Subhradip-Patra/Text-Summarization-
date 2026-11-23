# Project Notes

Running log of decisions, settings and results. Newest log entries at the bottom.

## Decisions
- Folder layout: `data/`, `src/`, `notebooks/`, `results/` (see README.md).
- Data and model weights are kept out of git (too large; data can be re-downloaded).
- Package versions not pinned yet; pin them after the first working Colab run.
- Two requirement files: `requirements.txt` (light, local: data, baselines,
  ROUGE) and `requirements-colab.txt` (torch, transformers etc. for GPU training).
  Reason: no need to install large GPU packages on a PC that never trains.

## Settings
_(dataset subset sizes, model hyperparameters, ROUGE tokenizer, etc. go here)_

## Results
_(ROUGE tables for Lead-3, TextRank and mT5-small, English and Bengali)_

## Log
- **2026-11-23**: Project skeleton created: folders, requirements.txt, .gitignore,
  README.md, this file. Git repository initialised.
