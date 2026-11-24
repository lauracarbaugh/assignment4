from sklearn.metrics import (precision_score, recall_score, f1_score, precision_recall_curve)
import numpy as np
import matplotlib.pyplot as plt


def evaluate(results, metric):
    """Evaluate predicted matches using precision, recall, or F1."""

    y_true, y_pred = results

    if metric == "precision":
        return precision_score(y_true, y_pred, zero_division=0)

    elif metric == "recall":
        return recall_score(y_true, y_pred, zero_division=0)

    elif metric in ("f1", "f-1"):
        return f1_score(y_true, y_pred, zero_division=0)

    else:
        raise ValueError(f"Unknown evaluation metric: {metric}")


def optimize_threshold(y_true, y_scores, method):
    """Find the optimal similarity threshold using F1."""

    precision, recall, thresholds = precision_recall_curve(
        y_true, y_scores
    )

    # Align precision and recall with thresholds
    precision = precision[:-1]
    recall = recall[:-1]

    # Calculate F1 for each threshold
    f1_scores = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0
    )

    # Find the threshold with the highest F1
    best_index = np.argmax(f1_scores)
    best_threshold = thresholds[best_index]

    # Plot precision and recall
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, precision, label="Precision")
    plt.plot(thresholds, recall, label="Recall")

    plt.axvline(
        best_threshold,
        color="gray",
        linestyle="--",
        label=f"Optimal threshold: {best_threshold:.4f}"
    )

    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title(f"{method}: Precision and Recall by Threshold")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{method.lower()}_threshold.png")
    plt.close()

    return best_threshold
