# Day 5 - Support Vector Machine (SVM) Kernel Comparison

## Objective
Understand Support Vector Machines (SVM), explore different kernel functions, and compare Linear, Polynomial and RBF kernels using Scikit-learn.

## Dataset
Two Moons toy dataset (generated using `make_moons()` from Scikit-learn).

## Concepts Covered
- Support Vector Machine (SVM)
- Linear Kernel
- Polynomial Kernel
- Radial Basis Function (RBF) Kernel
- Feature Scaling
- Decision Boundaries
- Model Training and Testing
- Accuracy and Classification Report

## Models Implemented

1. SVM with Linear Kernel
2. SVM with Polynomial Kernel
3. SVM with RBF Kernel

## Implementation
- Generated a nonlinear classification dataset using `make_moons()`.
- Split the dataset into 80% training and 20% testing.
- Applied StandardScaler for feature scaling.
- Trained three SVM models using different kernels.
- Compared model performance using accuracy and classification reports.
- Visualized the decision boundaries of all three kernels.
- Saved the model comparison results in a CSV file.

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

## Output
- Training and testing sample counts
- Accuracy scores for all three kernels
- Classification reports
- Decision boundary comparison visualization
- svm_kernel_comparison.csv
- svm_kernel_comparison.png

## Learning Outcome
Learned the fundamentals of Support Vector Machines, kernel functions, and feature scaling. Understood how Linear, Polynomial and RBF kernels create different decision boundaries and how to compare their classification performance using accuracy.