from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)
RANDOM_STATE = 42


def run_regression():
    """Train and evaluate a regression model on the real diabetes dataset."""
    data = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=RANDOM_STATE
    )

    model = make_pipeline(
        StandardScaler(),
        RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    metrics = {
        "dataset": "Scikit-learn Diabetes dataset",
        "model": "RandomForestRegressor",
        "test_samples": int(len(y_test)),
        "MAE": round(float(mean_absolute_error(y_test, predictions)), 3),
        "RMSE": round(float(np.sqrt(mse)), 3),
        "R2": round(float(r2_score(y_test, predictions)), 3),
    }

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, predictions, alpha=0.7)
    low = min(float(np.min(y_test)), float(np.min(predictions)))
    high = max(float(np.max(y_test)), float(np.max(predictions)))
    plt.plot([low, high], [low, high], "r--", label="Ideal prediction")
    plt.xlabel("Actual target")
    plt.ylabel("Predicted target")
    plt.title("Regression: Actual vs Predicted")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS / "regression_actual_vs_predicted.png", dpi=150)
    plt.close()
    return metrics


def run_classification():
    """Train and evaluate a classifier on the real breast cancer dataset."""
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=data.target,
    )

    model = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced"
        ),
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "dataset": "Scikit-learn Breast Cancer Wisconsin dataset",
        "model": "RandomForestClassifier",
        "test_samples": int(len(y_test)),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "classification_report": classification_report(
            y_test, predictions, target_names=data.target_names, output_dict=True
                    ),
    }

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=data.target_names, cmap="Blues"
    )
    plt.title("Classification: Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUTS / "classification_confusion_matrix.png", dpi=150)
    plt.close()

    return metrics


def run_clustering_and_pca():
    """Apply K-means and PCA to the real Wine dataset."""
    data = load_wine()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data.data)

    # Apply K-means clustering
    kmeans = KMeans(
        n_clusters=3,
        random_state=RANDOM_STATE,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(X_scaled)
    silhouette = silhouette_score(X_scaled, cluster_labels)

    # Apply PCA to reduce 13 features to 2 components
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)

    # Visualize clusters
    plt.figure(figsize=(7, 5))

    scatter = plt.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=cluster_labels,
        cmap="viridis",
        alpha=0.8
    )

    plt.xlabel(
        f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)"
    )
    plt.ylabel(
        f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)"
    )

    plt.title("Wine Dataset: K-means Clusters Visualized with PCA")
    plt.colorbar(scatter, label="K-means cluster")
    plt.tight_layout()

    plt.savefig(OUTPUTS / "kmeans_pca_clusters.png", dpi=150)
    plt.close()

    return {
        "dataset": "Scikit-learn Wine recognition dataset",
        "features_before_PCA": int(data.data.shape[1]),
        "PCA_components": 2,
        "explained_variance_ratio": [
            round(float(value), 4)
            for value in pca.explained_variance_ratio_
        ],
        "total_variance_explained_by_2_components": round(
            float(np.sum(pca.explained_variance_ratio_)), 4
        ),
        "KMeans_clusters": 3,
        "KMeans_inertia": round(float(kmeans.inertia_), 3),
        "silhouette_score": round(float(silhouette), 4),
        "cluster_sizes": {
            str(int(label)): int(count)
            for label, count in zip(
                *np.unique(cluster_labels, return_counts=True)
            )
        },
    }


def main():
    print("=" * 65)
    print("WEEK 1 MACHINE LEARNING PROJECT")
    print("=" * 65)

    results = {
        "regression": run_regression(),
        "classification": run_classification(),
        "kmeans_and_pca": run_clustering_and_pca(),
    }

    # Save all results in JSON format
    results_path = OUTPUTS / "results.json"

    results_path.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8"
    )

    print("\nREGRESSION")

    for key, value in results["regression"].items():
        print(f"{key}: {value}")

    print("\nCLASSIFICATION")

    print("Dataset:", results["classification"]["dataset"])
    print("Model:", results["classification"]["model"])
    print("Test samples:", results["classification"]["test_samples"])
    print(
        "Accuracy:",
        f"{results['classification']['accuracy']:.2%}"
    )

    print("\nK-MEANS + PCA")

    for key, value in results["kmeans_and_pca"].items():
        print(f"{key}: {value}")

    print("\nPlots and metrics saved in:", OUTPUTS)
    print("Project completed successfully.")


if __name__ == "__main__":
    main()