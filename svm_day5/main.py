import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report


# 1. Create a toy dataset
X, y = make_moons(
    n_samples=400,
    noise=0.25,
    random_state=42
)

# 2. Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("SVM Kernel Comparison")
print("-" * 40)
print(f"Total samples: {len(X)}")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")


# 3. Define SVM models with different kernels
kernels = {
    "Linear": SVC(kernel="linear", C=1.0),
    "Polynomial": SVC(kernel="poly", degree=3, C=1.0),
    "RBF": SVC(kernel="rbf", C=1.0, gamma="scale")
}

results = []
trained_models = {}

# 4. Train and evaluate each model
for name, model in kernels.items():

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    trained_models[name] = pipeline

    results.append({
        "Kernel": name,
        "Accuracy": accuracy
    })

    print(f"\n{name} Kernel")
    print(f"Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, predictions))


# 5. Compare model results
results_df = pd.DataFrame(results)

print("\nKernel Performance Comparison")
print(results_df.to_string(index=False))

results_df.to_csv("svm_kernel_comparison.csv", index=False)

# 6. Visualize the decision boundaries
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

grid = np.c_[xx.ravel(), yy.ravel()]

for ax, (name, pipeline) in zip(axes, trained_models.items()):

    predictions = pipeline.predict(grid)
    predictions = predictions.reshape(xx.shape)

    ax.contourf(
        xx,
        yy,
        predictions,
        alpha=0.3,
        cmap="coolwarm"
    )

    ax.scatter(
        X_train[:, 0],
        X_train[:, 1],
        c=y_train,
        cmap="coolwarm",
        edgecolors="black",
        s=25,
        label="Training data"
    )

    ax.scatter(
        X_test[:, 0],
        X_test[:, 1],
        c=y_test,
        cmap="coolwarm",
        marker="x",
        s=35,
        label="Testing data"
    )

    ax.set_title(f"{name} Kernel")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")

axes[0].legend(loc="best")
plt.suptitle("SVM Decision Boundary Comparison")
plt.tight_layout()
plt.savefig("svm_kernel_comparison.png", dpi=300)
plt.show()

# 7. Explain when to use each kernel
print("\nWhen Should You Use Each Kernel?")
print("-" * 40)

print("""
1. LINEAR KERNEL:
   Use when the data can be separated approximately
   using a straight decision boundary.

2. POLYNOMIAL KERNEL:
   Use when the relationship between features is
   nonlinear and polynomial-shaped boundaries are useful.

3. RBF KERNEL:
   Use when the data has complex nonlinear patterns
   and a flexible decision boundary is required.
""")

