"""Train, compare, evaluate, and save UniAssist intent classifiers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

from src.evaluation import save_evaluation, score_predictions
from src.feature_extraction import create_vectorizer
from src.preprocessing import ensure_nltk_resources, preprocess_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "intents.json"
MODEL_DIRECTORY = PROJECT_ROOT / "models"
TEST_SIZE = 0.25
RANDOM_STATE = 42


def load_training_examples() -> tuple[list[str], list[str], dict[str, dict[str, Any]]]:
    """Load and validate patterns and response sets from the JSON dataset."""
    with DATA_PATH.open(encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)

    examples: list[str] = []
    labels: list[str] = []
    intents_by_tag: dict[str, dict[str, Any]] = {}
    for intent in dataset.get("intents", []):
        tag = intent.get("tag")
        patterns = intent.get("patterns")
        responses = intent.get("responses")
        if not isinstance(tag, str) or not tag:
            raise ValueError("Every intent must have a non-empty string 'tag'.")
        if tag in intents_by_tag:
            raise ValueError(f"Duplicate intent tag found: {tag}")
        if not isinstance(patterns, list) or len(patterns) < 20:
            raise ValueError(f"Intent '{tag}' must contain at least 20 patterns.")
        if not isinstance(responses, list) or len(responses) < 3:
            raise ValueError(f"Intent '{tag}' must contain at least 3 responses.")
        if not all(isinstance(item, str) and item.strip() for item in patterns):
            raise ValueError(f"Intent '{tag}' contains an empty or invalid pattern.")
        if not all(isinstance(item, str) and item.strip() for item in responses):
            raise ValueError(f"Intent '{tag}' contains an empty or invalid response.")

        intents_by_tag[tag] = intent
        examples.extend(patterns)
        labels.extend([tag] * len(patterns))

    if len(intents_by_tag) < 8:
        raise ValueError("The dataset must contain at least 8 intents.")
    if not examples:
        raise ValueError("The dataset does not contain any training patterns.")
    return examples, labels, intents_by_tag


def train_and_evaluate() -> dict[str, Any]:
    """Evaluate on a held-out split, then refit the winner on all examples."""
    ensure_nltk_resources()
    raw_texts, labels, _ = load_training_examples()
    processed_texts = [preprocess_text(text) for text in raw_texts]
    if any(not text for text in processed_texts):
        raise ValueError("At least one dataset pattern is empty after preprocessing.")

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        processed_texts,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    candidates = {
        "Naive Bayes": MultinomialNB(),
        "SVM": CalibratedClassifierCV(
            estimator=SVC(kernel="linear", random_state=RANDOM_STATE),
            cv=3,
            ensemble=False,
        ),
    }
    evaluation_vectorizer = create_vectorizer()
    train_features = evaluation_vectorizer.fit_transform(train_texts)
    test_features = evaluation_vectorizer.transform(test_texts)
    results: list[dict[str, Any]] = []
    predictions: dict[str, list[str]] = {}
    for name, classifier in candidates.items():
        classifier.fit(train_features, train_labels)
        model_predictions = classifier.predict(test_features).tolist()
        predictions[name] = model_predictions
        results.append(score_predictions(name, test_labels, model_predictions))

    selected_result = max(
        results,
        key=lambda result: (result["f1_weighted"], result["accuracy"]),
    )
    selected_name = selected_result["model"]

    # Keep evaluation isolated: only after scoring do we fit the deployable
    # vectorizer and classifier on the complete dataset.
    final_vectorizer = create_vectorizer()
    all_features = final_vectorizer.fit_transform(processed_texts)
    final_classifier = clone(candidates[selected_name])
    final_classifier.fit(all_features, labels)

    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_classifier, MODEL_DIRECTORY / "intent_classifier.joblib")
    joblib.dump(final_vectorizer, MODEL_DIRECTORY / "tfidf_vectorizer.joblib")
    metadata = {
        "selected_model": selected_name,
        "confidence_threshold": 0.20,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "pattern_count": len(processed_texts),
        "intent_count": len(set(labels)),
    }
    (MODEL_DIRECTORY / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    save_evaluation(
        results,
        selected_name,
        test_labels,
        predictions[selected_name],
        sorted(set(labels)),
        MODEL_DIRECTORY,
    )
    return metadata | {
        "comparison": [
            {key: value for key, value in result.items() if key != "classification_report"}
            for result in results
        ],
    }


def main() -> None:
    summary = train_and_evaluate()
    print(f"Selected model: {summary['selected_model']}")
    print("Held-out comparison:")
    for result in summary["comparison"]:
        print(
            f"  {result['model']}: "
            f"accuracy={result['accuracy']:.3f}, "
            f"precision={result['precision_weighted']:.3f}, "
            f"recall={result['recall_weighted']:.3f}, "
            f"F1={result['f1_weighted']:.3f}"
        )
    print(f"Saved models and evaluation artifacts to: {MODEL_DIRECTORY}")


if __name__ == "__main__":
    main()
