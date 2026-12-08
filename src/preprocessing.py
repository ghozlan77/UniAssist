"""Text normalization and NLTK-based preprocessing for UniAssist."""

from __future__ import annotations

import logging
import unicodedata
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer

_TOKENIZER = RegexpTokenizer(r"[a-zA-Z0-9]+(?:'[a-zA-Z0-9]+)?")
_LEMMATIZER = WordNetLemmatizer()
_RESOURCE_PATHS = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
}
_FALLBACK_STOP_WORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been
    before being below between both but by can could did do does doing down during
    each few for from further had has have having he her here hers herself him
    himself his how i if in into is it its itself just me more most my myself no
    nor not of off on once only or other our ours ourselves out over own same she
    should so some such than that the their theirs them themselves then there
    these they this those through to too under until up very was we were what when
    where which while who whom why will with would you your yours yourself
    yourselves
    """.split()
)


@lru_cache(maxsize=1)
def _available_resources() -> tuple[bool, bool]:
    """Try to make NLTK corpora available and report which ones were found."""
    available: list[bool] = []
    for package, resource_path in _RESOURCE_PATHS.items():
        try:
            nltk.data.find(resource_path)
            available.append(True)
            continue
        except LookupError:
            pass

        nltk.download(package, quiet=True)
        try:
            nltk.data.find(resource_path)
            available.append(True)
        except LookupError:
            available.append(False)
    return available[0], available[1]


def ensure_nltk_resources() -> None:
    """Prepare optional corpora or report that offline preprocessing will be used."""
    stopwords_available, wordnet_available = _available_resources()
    if not stopwords_available or not wordnet_available:
        missing_resources = [
            name
            for name, available in (
                ("stopwords", stopwords_available),
                ("wordnet", wordnet_available),
            )
            if not available
        ]
        logging.warning(
            "NLTK corpora unavailable (%s); using the built-in English stop-word "
            "list and lightweight noun lemmatization for offline operation.",
            ", ".join(missing_resources),
        )


@lru_cache(maxsize=1)
def _english_stop_words() -> frozenset[str]:
    stopwords_available, _ = _available_resources()
    if stopwords_available:
        return frozenset(stopwords.words("english"))
    return _FALLBACK_STOP_WORDS


def _offline_noun_lemma(token: str) -> str:
    """Handle common English noun plurals when WordNet data is unavailable."""
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 4 and token.endswith("sses"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def preprocess_text(text: str) -> str:
    """Normalize, tokenize, remove English stop words, and lemmatize text."""
    if not isinstance(text, str):
        raise TypeError("Text to preprocess must be a string.")

    normalized_text = unicodedata.normalize("NFKC", text).casefold()
    tokens = _TOKENIZER.tokenize(normalized_text)
    if not tokens:
        return ""

    excluded_words = _english_stop_words()
    _, wordnet_available = _available_resources()
    useful_tokens = []
    for token in tokens:
        if token in excluded_words:
            continue
        if wordnet_available:
            try:
                token = _LEMMATIZER.lemmatize(token)
            except LookupError:
                token = _offline_noun_lemma(token)
        else:
            token = _offline_noun_lemma(token)
        useful_tokens.append(token)
    return " ".join(useful_tokens)
