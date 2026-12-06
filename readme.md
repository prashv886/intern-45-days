# Intern – 45 Days Challenge

## Day 1 – Environment Setup

### Tools Installed

- Python
- Visual Studio Code
- Git
- GitHub
- Claude Code

### Learning Outcome

Configured my development environment
and learned the basics of version control


## Day 2 – Linear Regression with Gradient Descent

### Tools Used

- Python
- NumPy
- Matplotlib
- Visual Studio Code
- Git and GitHub

### Task Completed

Implemented a simple linear regression model using NumPy and gradient descent. Used Matplotlib to visualize the cost reduction.

### Learning Outcome

Learned the basics of linear regression, cost function, and how gradient descent improves model predictions by reducing errors.


## Day 3 – Logistic Regression from Scratch

### Tools Used

- Python
- NumPy
- Matplotlib
- Visual Studio Code
- Git and GitHub

### Task Completed

Implemented a Logistic Regression model from scratch using NumPy and gradient descent. Created a simple dataset to predict student pass or fail based on study hours and practice tests. Implemented the sigmoid function, binary cross-entropy loss, and plotted the decision boundary.

### Learning Outcome

Learned the fundamentals of logistic regression, sigmoid function, binary cross-entropy loss, and gradient descent. Understood how a machine learning model performs binary classification by learning weights and bias to improve its predictions.


## Day 4 – Model Evaluation and Comparison

### Tools Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Visual Studio Code
- Git and GitHub

### Task Completed

Implemented a machine learning classification project using the Breast Cancer Wisconsin dataset from Scikit-learn. Trained and compared Decision Tree and Random Forest classifiers. Performed training, validation, and testing data splitting (60:20:20) and applied 5-Fold Cross-Validation to evaluate model performance. Compared models using accuracy, precision, recall, and F1-score, and selected the best-performing model based on validation results.

### Learning Outcome

Learned the fundamentals of model evaluation, train-validation-test splitting, and cross-validation. Understood how to compare classification algorithms using different evaluation metrics and how to select the best-performing model. Achieved 94.74% test accuracy using the Random Forest classifier.


# Day 5 – Support Vector Machine (SVM) Kernel Comparison

## Tools Used
- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Visual Studio Code
- Git and GitHub

## Task Completed
Implemented Support Vector Machine (SVM) classification using three different kernels: Linear, Polynomial, and Radial Basis Function (RBF). Used a toy dataset generated with Scikit-learn's `make_moons()` function. Trained and evaluated the three models, compared their accuracy, and visualized their decision boundaries.

## Kernel Comparison
- **Linear Kernel:** Suitable for approximately linearly separable data.
- **Polynomial Kernel:** Suitable for nonlinear relationships with polynomial patterns.
- **RBF Kernel:** Suitable for complex nonlinear datasets requiring flexible decision boundaries.

## Learning Outcome
Learned the fundamentals of Support Vector Machines, kernel functions, feature scaling, and decision boundaries. Understood how Linear, Polynomial, and RBF kernels handle different types of classification problems and how to compare their performance using accuracy.


# Day 6 – Error Analysis: Bias-Variance Diagnosis and Model Improvement

## Tools Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Jupyter Notebook
- Visual Studio Code
- Git and GitHub

## Task Completed

Created an Error Analysis Jupyter Notebook using the Breast Cancer Wisconsin dataset from Scikit-learn. Analyzed the performance of Decision Tree and Random Forest classifiers by comparing training accuracy, validation accuracy, and 5-Fold Cross-Validation results to identify high bias and high variance.

Identified an evaluation issue where the default positive class was set to benign (class 1) instead of malignant (class 0). Corrected the evaluation metrics to focus on malignant predictions and analyzed model errors using confusion matrices, precision, recall, and F1-score.

Implemented probability threshold tuning for the Random Forest classifier, adjusting the decision threshold from 0.50 to 0.28 using validation data. Compared the model's performance before and after the improvement.

## Error Analysis and Model Improvement

- **Bias-Variance Diagnosis:** Compared training and validation performance to identify overfitting and generalization differences.
- **Evaluation Correction:** Updated the evaluation to measure malignant-class precision, recall, and F1-score correctly.
- **Threshold Tuning:** Adjusted the Random Forest classification threshold to improve malignant detection.
- **Performance Comparison:** Reduced false negatives from 3 to 0 on the held-out test set, while observing an increase in false positives from 3 to 7.

## Performance Improvement

- **Before Threshold Tuning:** 94.74% test accuracy and 92.86% malignant recall.
- **After Threshold Tuning:** 93.86% test accuracy and 100% malignant recall.

The improvement increased malignant detection on the test set, although it also increased false positives, demonstrating the trade-off between precision and recall.

## Learning Outcome

Learned how to perform systematic error analysis, diagnose bias and variance, and identify overfitting by comparing training, validation, and cross-validation performance. Understood the importance of selecting the correct positive class when evaluating classification models. Gained practical experience with confusion matrices, false positives, false negatives, precision-recall trade-offs, and probability threshold tuning to improve model predictions.
