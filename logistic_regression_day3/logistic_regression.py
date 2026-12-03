import numpy as np
import matplotlib.pyplot as plt


def sigmoid(z):
    """Convert a score into a probability between 0 and 1."""
    # Clipping prevents overflow in exp() for very large values.
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def train_logistic_regression(X, y, learning_rate=0.1, epochs=3000):
    """Train logistic regression with batch gradient descent.

    X must already be scaled. The function returns the learned weights,
    bias, and a list of loss values.
    """
    number_of_samples, number_of_features = X.shape
    weights = np.zeros(number_of_features)
    bias = 0.0
    losses = []
    epsilon = 1e-15  # Small value to keep log() finite.

    for _ in range(epochs):
        # Forward pass: calculate predicted probabilities.
        probabilities = sigmoid(X @ weights + bias)

        # Binary cross-entropy loss.
        probabilities_safe = np.clip(probabilities, epsilon, 1.0 - epsilon)
        loss = -np.mean(
            y * np.log(probabilities_safe)
            + (1 - y) * np.log(1 - probabilities_safe)
        )
        losses.append(loss)

        # Gradients of the loss with respect to weights and bias.
        error = probabilities - y
        weight_gradient = (X.T @ error) / number_of_samples
        bias_gradient = np.mean(error)

        # Gradient-descent update.
        weights -= learning_rate * weight_gradient
        bias -= learning_rate * bias_gradient

    return weights, bias, losses


def main():
    # Create a repeatable small dataset.
    # Feature 1: hours studied. Feature 2: practice tests completed.
    rng = np.random.default_rng(42)
    not_passed = rng.normal(loc=[2.0, 1.5], scale=[1.0, 0.9], size=(30, 2))
    passed = rng.normal(loc=[5.5, 4.5], scale=[1.0, 1.0], size=(30, 2))

    X = np.vstack((not_passed, passed))
    y = np.concatenate((np.zeros(len(not_passed)), np.ones(len(passed))))

    # Shuffle and split into training (80%) and test (20%) sets.
    indices = rng.permutation(len(X))
    split_at = int(0.8 * len(X))
    train_indices = indices[:split_at]
    test_indices = indices[split_at:]
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]

    # Scale using training-set statistics only (avoids test-data leakage).
    feature_mean = X_train.mean(axis=0)
    feature_std = X_train.std(axis=0)
    X_train_scaled = (X_train - feature_mean) / feature_std
    X_test_scaled = (X_test - feature_mean) / feature_std

    # Train our own model (no sklearn or other ML model is used).
    weights, bias, losses = train_logistic_regression(
        X_train_scaled, y_train, learning_rate=0.1, epochs=3000
    )

    # Evaluate on data the model did not train on.
    test_probabilities = sigmoid(X_test_scaled @ weights + bias)
    test_predictions = (test_probabilities >= 0.5).astype(int)
    test_accuracy = np.mean(test_predictions == y_test) * 100

    print("LOGISTIC REGRESSION FROM SCRATCH")
    print("--------------------------------")
    print(f"Training samples : {len(X_train)}")
    print(f"Test samples     : {len(X_test)}")
    print(f"Final train loss : {losses[-1]:.4f}")
    print(f"Test accuracy    : {test_accuracy:.2f}%")
    print("Learned weights  :", np.round(weights, 3))
    print(f"Learned bias     : {bias:.3f}")

    # Create a grid in the original feature units for the decision-boundary plot.
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    grid_x, grid_y = np.meshgrid(
        np.linspace(x_min, x_max, 250),
        np.linspace(y_min, y_max, 250),
    )
    grid_points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    grid_scaled = (grid_points - feature_mean) / feature_std
    grid_probabilities = sigmoid(grid_scaled @ weights + bias).reshape(grid_x.shape)

    plt.figure(figsize=(9, 6))
    plt.contourf(
        grid_x,
        grid_y,
        grid_probabilities,
        levels=[0.0, 0.5, 1.0],
        alpha=0.22,
        cmap="coolwarm",
    )
    plt.contour(
        grid_x,
        grid_y,
        grid_probabilities,
        levels=[0.5],
        colors="black",
        linewidths=2,
    )

    # Show training and test samples with different marker styles.
    plt.scatter(
        X_train[y_train == 0, 0], X_train[y_train == 0, 1],
        label="Not passed (training)", marker="o", edgecolors="black"
    )
    plt.scatter(
        X_train[y_train == 1, 0], X_train[y_train == 1, 1],
        label="Passed (training)", marker="o", edgecolors="black"
    )
    plt.scatter(
        X_test[:, 0], X_test[:, 1],
        label="Test samples", marker="x", s=85, linewidths=2, color="black"
    )

    plt.xlabel("Hours studied")
    plt.ylabel("Practice tests completed")
    plt.title(f"Logistic Regression Decision Boundary (Test accuracy: {test_accuracy:.1f}%)")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig("decision_boundary.png", dpi=150)
    print("\nDecision-boundary plot saved as: decision_boundary.png")
    plt.show()


if __name__ == "__main__":
    main()
