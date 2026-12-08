"""Held-out evaluation helpers and report/plot generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def score_predictions(
    model_name: str,
    actual_labels: list[str],
    predicted_labels: list[str],
) -> dict[str, Any]:
    """Return standard weighted metrics and a per-class report."""
    return {
        "model": model_name,
        "accuracy": float(accuracy_score(actual_labels, predicted_labels)),
        "precision_weighted": float(
            precision_score(actual_labels, predicted_labels, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(actual_labels, predicted_labels, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(actual_labels, predicted_labels, average="weighted", zero_division=0)
        ),
        "classification_report": classification_report(
            actual_labels,
            predicted_labels,
            output_dict=True,
            zero_division=0,
        ),
    }


def save_evaluation(
    results: list[dict[str, Any]],
    selected_model_name: str,
    actual_labels: list[str],
    predicted_labels: list[str],
    labels: list[str],
    output_directory: Path,
) -> None:
    """Write comparable metrics and the selected model's test confusion matrix."""
    output_directory.mkdir(parents=True, exist_ok=True)

    summary_rows = [
        {
            key: value
            for key, value in result.items()
            if key != "classification_report"
        }
        for result in results
    ]
    metrics_frame = pd.DataFrame(summary_rows).set_index("model")
    metrics_frame.to_csv(output_directory / "model_comparison.csv")

    selected_result = next(
        result for result in results if result["model"] == selected_model_name
    )
    confusion = np.asarray(confusion_matrix(actual_labels, predicted_labels, labels=labels))
    report = {
        "selected_model": selected_model_name,
        "selection_rule": "Highest weighted F1-score, then highest accuracy.",
        "test_metrics": selected_result,
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion.tolist(),
        "comparison": summary_rows,
        "test_set_size": len(actual_labels),
    }
    (output_directory / "evaluation.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    figure, axis = plt.subplots(figsize=(11, 9))
    image = axis.imshow(confusion, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted intent",
        ylabel="Actual intent",
        title=f"{selected_model_name} confusion matrix (held-out test set)",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = confusion.max() / 2 if confusion.size else 0
    for row_index, column_index in np.ndindex(confusion.shape):
        axis.text(
            column_index,
            row_index,
            str(confusion[row_index, column_index]),
            ha="center",
            va="center",
            color="white" if confusion[row_index, column_index] > threshold else "black",
        )
    figure.tight_layout()
    figure.savefig(str(output_directory / "confusion_matrix.png"), dpi=160)
    plt.close(figure)
