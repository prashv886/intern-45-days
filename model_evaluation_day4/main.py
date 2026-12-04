import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# 1. Load the dataset
print("=" * 60)
print("DAY 3: MODEL EVALUATION AND COMPARISON")
print("=" * 60)

dataset = load_breast_cancer()

X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
y = dataset.target

print("\nDataset loaded successfully!")
print("Total samples:", X.shape[0])
print("Total features:", X.shape[1])
print("Classes:", dataset.target_names)


# 2. Train / Validation / Test split
# First separate 20% for testing
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Split remaining 80% into 60% training and 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("\nDATA SPLIT")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# 3. Define the models
models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42,
        n_jobs=-1
    )
}


# 4. Perform 5-fold cross-validation on training data
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_results = {}

print("\n5-FOLD CROSS-VALIDATION")
print("-" * 60)

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1
    )

    cv_results[name] = {
        "mean": scores.mean(),
        "std": scores.std()
    }

    print(f"\n{name}")
    print("Fold scores:", np.round(scores, 4))
    print(f"Mean accuracy: {scores.mean():.4f}")
    print(f"Standard deviation: {scores.std():.4f}")


# 5. Train models and evaluate on validation data
validation_results = {}

print("\nVALIDATION RESULTS")
print("-" * 60)

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    results = {
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions),
        "Recall": recall_score(y_val, predictions),
        "F1 Score": f1_score(y_val, predictions)
    }

    validation_results[name] = results

    print(f"\n{name}")

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")


# 6. Select the best model using validation F1-score
best_model_name = max(
    validation_results,
    key=lambda name: validation_results[name]["F1 Score"]
)

print("\nBEST MODEL:", best_model_name)


# 7. Retrain the selected model using training + validation data
X_train_full = pd.concat([X_train, X_val])

y_train_full = np.concatenate([y_train, y_val])

best_model = models[best_model_name]

best_model.fit(X_train_full, y_train_full)

print("\nBest model retrained successfully!")


# 8. Final evaluation on the untouched test set
test_predictions = best_model.predict(X_test)

print("\nFINAL TEST RESULTS")
print("=" * 60)

print("Selected model:", best_model_name)

print(
    "Test Accuracy:",
    round(accuracy_score(y_test, test_predictions), 4)
)

print(
    "Test Precision:",
    round(precision_score(y_test, test_predictions), 4)
)

print(
    "Test Recall:",
    round(recall_score(y_test, test_predictions), 4)
)

print(
    "Test F1 Score:",
    round(f1_score(y_test, test_predictions), 4)
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=dataset.target_names
    )
)

print("Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))


# 9. Compare both models
comparison = pd.DataFrame(validation_results).T

print("\nMODEL COMPARISON")
print("=" * 60)
print(comparison.round(4))

comparison.to_csv("model_comparison.csv")

print("\nResults saved to model_comparison.csv")
print("\nDay 3 task completed successfully!")
