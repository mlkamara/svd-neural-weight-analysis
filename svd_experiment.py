import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def compute_low_rank_approx(W: np.ndarray, k: int) -> np.ndarray:
    """Computes the rank-k approximation of matrix W using SVD."""
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    U_k = U[:, :k]
    S_k = np.diag(S[:k])
    Vt_k = Vt[:k, :]
    return U_k @ S_k @ Vt_k


def main():
    os.makedirs("results", exist_ok=True)

    # 1. Load and standardize dataset (64 input features -> 10 digit classes)
    digits = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(
        digits.data, digits.target, test_size=0.25, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 2. Train a 2-layer neural network (64 -> 64 -> 10)
    mlp = MLPClassifier(
        hidden_layer_sizes=(64,),
        activation="relu",
        max_iter=300,
        random_state=42,
    )
    mlp.fit(X_train, y_train)
    baseline_acc = mlp.score(X_test, y_test)
    print(f"Baseline Full-Rank (k=64) Test Accuracy: {baseline_acc:.4f}")

    # 3. Extract first layer weight matrix W (shape: 64 x 64)
    W_orig = mlp.coefs_[0].copy()
    _, singular_values, _ = np.linalg.svd(W_orig, full_matrices=False)

    # 4. Evaluate accuracy & relative Frobenius error across ranks k = 1..64
    ranks = list(range(1, W_orig.shape[1] + 1))
    accuracies = []
    frobenius_errors = []
    orig_norm = np.linalg.norm(W_orig, ord="fro")

    for k in ranks:
        W_k = compute_low_rank_approx(W_orig, k)
        mlp.coefs_[0] = W_k

        acc = mlp.score(X_test, y_test)
        rel_error = np.linalg.norm(W_orig - W_k, ord="fro") / orig_norm

        accuracies.append(acc)
        frobenius_errors.append(rel_error)

    # Restore original weights
    mlp.coefs_[0] = W_orig

    # Print key milestone ranks
    for k_check in [1, 4, 8, 16, 32, 64]:
        idx = k_check - 1
        print(
            f"Rank k={k_check:2d} | Accuracy: {accuracies[idx]:.4f} | "
            f"Relative Frobenius Error: {frobenius_errors[idx]:.4f}"
        )

    # 5. Plot results
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left subplot: Singular Value Spectrum
    axes[0].plot(ranks, singular_values, marker="o", markersize=3, color="#1f77b4")
    axes[0].set_title("Singular Value Spectrum of Weight Matrix $W_1$")
    axes[0].set_xlabel("Singular Value Index ($i$)")
    axes[0].set_ylabel("Singular Value ($\\sigma_i$)")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Right subplot: Accuracy vs. Rank k
    axes[1].plot(ranks, accuracies, label="Test Accuracy", color="#2ca02c", linewidth=2)
    axes[1].plot(
        ranks,
        frobenius_errors,
        label="Relative Frobenius Error",
        color="#d62728",
        linestyle="--",
    )
    axes[1].axhline(
        baseline_acc, color="gray", linestyle=":", label=f"Full-Rank Acc ({baseline_acc:.2f})"
    )
    axes[1].set_title("Model Robustness Under Rank-$k$ SVD Truncation")
    axes[1].set_xlabel("Retained Rank ($k$)")
    axes[1].set_ylabel("Score / Relative Error")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    output_path = "results/svd_truncation_analysis.png"
    plt.savefig(output_path, dpi=200)
    print(f"\nSaved figure to {output_path}")


if __name__ == "__main__":
    main()