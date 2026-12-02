from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def compute_cost(X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
    """Return J(theta) = (1 / 2m) * sum((X @ theta - y) ** 2)."""
    m = y.shape[0]
    predictions = X @ theta
    errors = predictions - y
    return float((1 / (2 * m)) * np.sum(errors ** 2))


def gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    learning_rate: float,
    iterations: int,
) -> tuple[np.ndarray, list[float]]:
    """Optimize theta and return the learned parameters and cost history."""
    m = y.shape[0]
    cost_history = [compute_cost(X, y, theta)]

    for _ in range(iterations):
        predictions = X @ theta
        errors = predictions - y

        # Gradient of the mean squared-error cost function.
        gradient = (1 / m) * (X.T @ errors)

        # Update the intercept and slope together.
        theta = theta - learning_rate * gradient
        cost_history.append(compute_cost(X, y, theta))

    return theta, cost_history


def main() -> None:
    # Small example dataset: hours studied (x) and exam score (y).
    x = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    y = np.array([35, 40, 50, 55, 65, 70], dtype=float)

    # Add a column of ones so theta[0] is the intercept and theta[1] is the slope.
    X = np.column_stack((np.ones(x.shape[0]), x))

    theta = np.zeros(X.shape[1], dtype=float)
    learning_rate = 0.05
    iterations = 1000

    initial_cost = compute_cost(X, y, theta)
    theta, cost_history = gradient_descent(
        X=X,
        y=y,
        theta=theta,
        learning_rate=learning_rate,
        iterations=iterations,
    )
    final_cost = cost_history[-1]

    print("LINEAR REGRESSION USING NUMPY + GRADIENT DESCENT")
    print("------------------------------------------------")
    print(f"Learning rate : {learning_rate}")
    print(f"Iterations    : {iterations}")
    print(f"Initial cost  : {initial_cost:.4f}")
    print(f"Final cost    : {final_cost:.4f}")
    print(f"Intercept     : {theta[0]:.4f}")
    print(f"Slope         : {theta[1]:.4f}")
    print(f"Prediction for 7 study hours: {theta[0] + theta[1] * 7:.2f} marks")

    # Save the required cost-versus-iteration plot.
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    plot_path = output_dir / "cost_history.png"

    plt.figure(figsize=(8, 5))
    plt.semilogy(range(len(cost_history)), cost_history, linewidth=2)
    plt.title("Gradient Descent: Cost Decreases Over Iterations")
    plt.xlabel("Iteration")
    plt.ylabel("Cost J(theta) (log scale)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.show()

    print(f"\nCost graph saved to: {plot_path}")


if __name__ == "__main__":
    main()
