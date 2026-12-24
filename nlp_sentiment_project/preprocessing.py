"""Shared text preprocessing for the recurrent models and Streamlit app."""
from __future__ import annotations

import html
import re
from functools import lru_cache

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"(?<!\w)@\w+")
HTML_RE = re.compile(r"<[^>]+>")
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
NON_WORD_RE = re.compile(r"[^a-z\s]")
SPACE_RE = re.compile(r"\s+")
NEGATIONS = {"not", "no", "nor", "never"}
FALLBACK_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "of", "at", "by", "for",
    "with", "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off",
    "over", "under", "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "only", "own", "same", "so", "than", "too", "very",
    "can", "will", "just", "should", "now", "is", "am", "are", "was", "were", "be",
    "been", "being", "do", "does", "did", "doing", "have", "has", "had", "having",
    "this", "that", "these", "those", "it", "its", "i", "me", "my", "we", "our", "you",
    "your", "he", "she", "they", "them", "their", "what", "which", "who", "whom",
}


@lru_cache(maxsize=1)
def _nlp_helpers():
    """Use NLTK resources when present; fall back cleanly on fresh machines."""
    stopwords = FALLBACK_STOPWORDS
    lemmatizer = None
    try:
        from nltk.corpus import stopwords as nltk_stopwords
        from nltk.stem import WordNetLemmatizer
        stopwords = set(nltk_stopwords.words("english"))
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("tests")  # raises LookupError when WordNet is missing
    except (ImportError, LookupError):
        pass
    return stopwords, lemmatizer


def _expand_contractions(text: str) -> str:
    try:
        import contractions
        return contractions.fix(text)
    except ImportError:
        replacements = {
            "can't": "cannot", "won't": "will not", "shan't": "shall not",
            "n't": " not", "'re": " are", "'ve": " have", "'ll": " will",
            "'d": " would", "'m": " am", "'s": " is",
        }
        for short, full in replacements.items():
            text = re.sub(re.escape(short), full, text, flags=re.IGNORECASE)
        return text


def light_clean(text: str) -> str:
    """Light cleanup for transformer tokenizers; retain natural wording."""
    value = html.unescape(str(text or "")).lower()
    value = HTML_RE.sub(" ", value)
    value = URL_RE.sub(" ", value)
    value = MENTION_RE.sub(" ", value)
    value = re.sub(r"#([a-z0-9_]+)", r"\1", value)
    return SPACE_RE.sub(" ", value).strip()


def clean_text(text: str) -> str:
    """Normalize a tweet for Keras; preserve important negation words."""
    value = html.unescape(str(text or "")).lower()
    value = HTML_RE.sub(" ", value)
    value = URL_RE.sub(" ", value)
    value = MENTION_RE.sub(" ", value)
    value = re.sub(r"#([a-z0-9_]+)", r"\1", value)
    try:
        import emoji
        value = emoji.replace_emoji(value, replace=" ")
    except ImportError:
        value = re.sub(r"[^\x00-\x7f]", " ", value)
    value = _expand_contractions(value)
    value = NUMBER_RE.sub(" ", value)
    value = NON_WORD_RE.sub(" ", value)
    stopwords, lemmatizer = _nlp_helpers()
    words = []
    for word in value.split():
        if word in stopwords and word not in NEGATIONS:
            continue
        if lemmatizer is not None:
            try:
                word = lemmatizer.lemmatize(word)
            except LookupError:
                pass
        words.append(word)
    return SPACE_RE.sub(" ", " ".join(words)).strip()
