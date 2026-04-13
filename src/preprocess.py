import re
from typing import List

from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize

stemmer = PorterStemmer()


def preprocess_text(text: str) -> str:
    """Normalize text for robust FAQ matching."""
    lowered = text.lower().strip()
    alphanumeric = re.sub(r"[^a-z0-9\s]", " ", lowered)
    tokens: List[str] = wordpunct_tokenize(alphanumeric)
    filtered = [token for token in tokens if token.isalnum() and len(token) > 1]
    stemmed = [stemmer.stem(token) for token in filtered]
    return " ".join(stemmed)
