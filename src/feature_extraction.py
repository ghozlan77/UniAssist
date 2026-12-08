"""TF-IDF feature extraction utilities."""

from sklearn.feature_extraction.text import TfidfVectorizer


def create_vectorizer() -> TfidfVectorizer:
    """Create the shared TF-IDF configuration used by training and inference."""
    return TfidfVectorizer(
        lowercase=False,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
