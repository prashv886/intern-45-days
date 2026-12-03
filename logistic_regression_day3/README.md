# Logistic Regression from Scratch

This project implements binary logistic regression using **NumPy and gradient descent**. It does not use a prebuilt machine-learning classifier.

## What the program does

1. Creates a small, repeatable two-feature dataset (hours studied and practice tests completed).
2. Splits the data into training and test sets.
3. Scales the features using training-set statistics.
4. Implements the sigmoid function, binary cross-entropy loss, gradients, and gradient-descent updates.
5. Evaluates the model on the test set.
6. Plots the learned decision boundary and saves it as `decision_boundary.png`.

## Requirements

- Python 3.9 or later
- NumPy
- Matplotlib

## Run it

Open a terminal in this folder and run:

```bash
python -m pip install -r requirements.txt
python logistic_regression_from_scratch.py
```

The terminal prints the final loss and test accuracy. A plot window appears, and the image is saved as `decision_boundary.png` in the current folder.

## Main concepts

- **Sigmoid:** converts the model's score into a probability from 0 to 1.
- **Weights and bias:** parameters learned from the training data.
- **Binary cross-entropy:** measures prediction error.
- **Gradient descent:** updates the weights and bias to reduce the loss.
- **Decision boundary:** the line where the predicted probability is 0.5. Points on either side are assigned to different classes.

The dataset is synthetic and is intended for demonstrating the algorithm, not for making real pass/fail predictions.
