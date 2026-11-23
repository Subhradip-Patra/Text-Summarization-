# Project: Text Summarization using NLP and ML

## Goal
University project. Compare extractive baselines (Lead-3, TextRank)
against a fine-tuned multilingual transformer (mT5-small) on English
and Bengali news summarization, using the XL-Sum dataset (subsets).

## Deadline
23 Dec 2026. Plan: Week 1 setup/data/baselines, Week 2 first
fine-tuning run, Week 3 improve + evaluate, Week 4 demo + report.

## Rules for Claude
- I'm a student and must be able to explain every line to my examiners.
  Explain what you write in simple words. Keep code simple and commented.
- Show your plan before making big changes.
- GPU training runs on Google Colab or Kaggle, not locally.
  Keep training code runnable in a notebook.
- Default ROUGE tokenization breaks Bengali. Use a multilingual-safe
  approach and always check Bengali scores look sane.
- Keep a running NOTES.md with decisions, settings, and results.
- Don't add features outside this scope.
