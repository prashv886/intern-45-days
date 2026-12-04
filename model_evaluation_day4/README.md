
# Day 4 - Model Evaluation and Comparison

## Objective
Understand train/validation/test splitting, cross-validation, and compare Decision Tree and Random Forest classifiers using Scikit-learn.

## Dataset
Breast Cancer Wisconsin dataset (built into Scikit-learn).

## Concepts Covered
- Training, validation and testing split
- Stratified sampling
- 5-Fold Cross-Validation
- Decision Tree Classifier
- Random Forest Classifier
- Accuracy, Precision, Recall and F1-Score
- Confusion Matrix

## Models Implemented

1. Decision Tree Classifier
2. Random Forest Classifier

## Implementation
- Split dataset into 60% training, 20% validation and 20% testing.
- Applied 5-fold stratified cross-validation.
- Compared both models using validation metrics.
- Selected the best model based on F1-score.
- Evaluated the selected model on the test dataset.

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

## Output
- Cross-validation scores
- Model comparison
- Classification report
- Confusion matrix
- model_comparison.csv

## Learning Outcome
Learned how to evaluate machine learning models properly, understand cross-validation, and compare Decision Tree and Random Forest performance.
