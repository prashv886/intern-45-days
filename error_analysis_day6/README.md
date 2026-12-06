# Day 4 — Error Analysis Notebook

This folder contains an executed error-analysis notebook for the Breast Cancer Wisconsin classification exercise.

## Files

- `error_analysis.ipynb` — notebook with bias/variance diagnosis, validation error inspection, threshold selection, and held-out test evaluation.
- `bias_variance_comparison.csv` — train/validation and 5-fold cross-validation comparison from the executed run.
- `test_threshold_comparison.csv` — held-out test comparison between the default and tuned probability thresholds.
- `requirements.txt` — Python dependencies.

## Dataset

The notebook uses Scikit-learn's built-in `load_breast_cancer()` dataset. No external CSV is required.

Target encoding:
- `0`: malignant
- `1`: benign

The supplied evaluation script used Scikit-learn's default positive class (`1`) for precision, recall, and F1. This notebook explicitly evaluates malignant cases as the positive class with `pos_label=0`.

## Run locally

From this folder:

```bash
python -m pip install -r requirements.txt
jupyter notebook error_analysis.ipynb
```

Run all cells from top to bottom. The notebook uses the same stratified 60/20/20 split and `random_state=42` as the supplied code.

## What was investigated

- Train vs validation scores and 5-fold cross-validation scores to diagnose bias and variance.
- False negatives (malignant predicted benign) and false positives on validation data.
- A validation-selected probability threshold targeting at least 95% malignant recall.
- One final evaluation on the untouched test set.

## Important interpretation

The tuned threshold is a deliberate trade-off, not an improvement in every metric. In this run, it reduced test false negatives from 3 to 0 and raised malignant recall from about 92.9% to 100%, while lowering accuracy and precision and increasing false positives from 3 to 7.

The notebook's final cell recreates `random_forest_malignant_threshold.joblib` locally.

This notebook is for an educational ML exercise only. It is not a clinical diagnostic system.
