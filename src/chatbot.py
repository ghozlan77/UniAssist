"""Intent-based response logic for the UniAssist Streamlit application."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import joblib

from src.preprocessing import ensure_nltk_resources, preprocess_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRECTORY = PROJECT_ROOT / "models"
FALLBACK_RESPONSES = (
    "I'm not sure about that yet. I can help with admissions, courses, exams, "
    "fees, campus facilities, and student support.",
    "That question is outside my university guide. Try asking about registration, "
    "scholarships, exams, or campus services.",
    "I don't have a reliable answer for that. Please ask me a university-related "
    "question, or contact the Student Help Desk for personal assistance.",
)


class UniAssistChatbot:
    """Load trained artifacts and answer university-related questions."""

    def __init__(self) -> None:
        ensure_nltk_resources()
        classifier_path = MODEL_DIRECTORY / "intent_classifier.joblib"
        vectorizer_path = MODEL_DIRECTORY / "tfidf_vectorizer.joblib"
        metadata_path = MODEL_DIRECTORY / "model_metadata.json"
        missing_paths = [
            path.name
            for path in (classifier_path, vectorizer_path, metadata_path)
            if not path.exists()
        ]
        if missing_paths:
            missing_list = ", ".join(missing_paths)
            raise FileNotFoundError(
                f"UniAssist model files are missing ({missing_list}). "
                "Train the models first with: python -m src.train"
            )

        self.classifier: Any = joblib.load(classifier_path)
        self.vectorizer: Any = joblib.load(vectorizer_path)
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        with (PROJECT_ROOT / "data" / "intents.json").open(encoding="utf-8") as data_file:
            dataset = json.load(data_file)
        self.responses_by_tag: dict[str, list[str]] = {
            intent["tag"]: intent["responses"] for intent in dataset["intents"]
        }
        self.confidence_threshold = float(
            self.metadata.get("confidence_threshold", 0.20)
        )

    def get_response(self, question: str) -> str:
        """Return a response for a question, or a safe prompt/fallback."""
        if not isinstance(question, str):
            return "Please enter your question as text."
        if not question.strip():
            return "Please type a question and I'll do my best to help."

        processed_question = preprocess_text(question)
        if not processed_question:
            return "Please include a few words in your question so I can help."

        features = self.vectorizer.transform([processed_question])
        probabilities = self.classifier.predict_proba(features)[0]
        best_index = int(probabilities.argmax())
        confidence = float(probabilities[best_index])
        if confidence < self.confidence_threshold:
            return random.choice(FALLBACK_RESPONSES)

        intent_tag = str(self.classifier.classes_[best_index])
        responses = self.responses_by_tag.get(intent_tag)
        if not responses:
            raise ValueError(f"No response set exists for predicted intent '{intent_tag}'.")
        question_terms = set(processed_question.split())
        response_scores = [
            (
                len(question_terms & set(preprocess_text(response).split())),
                response,
            )
            for response in responses
        ]
        best_score = max(score for score, _ in response_scores)
        best_responses = [
            response for score, response in response_scores if score == best_score
        ]
        return best_responses[0]
