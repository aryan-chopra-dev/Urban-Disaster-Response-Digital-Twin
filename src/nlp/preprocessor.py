import re
import string
from typing import List
from src.utils.logger import logger

class TextPreprocessor:
    """Preprocesses raw 311 incident text descriptions for NLP modeling."""

    def __init__(self, remove_stopwords: bool = True):
        self.remove_stopwords = remove_stopwords
        # Standard English stopwords subset
        self.stopwords = {
            "a", "an", "the", "and", "or", "but", "if", "because", "as", "until", "while",
            "of", "at", "by", "for", "with", "about", "against", "between", "into", "through",
            "during", "before", "after", "above", "below", "to", "from", "up", "down", "in",
            "out", "on", "off", "over", "under", "again", "further", "then", "once", "here",
            "there", "when", "where", "why", "how", "all", "any", "both", "each", "few",
            "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own",
            "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should"
        }

    def clean_text(self, text: str) -> str:
        """Normalizes casing, strips special characters and extra whitespace."""
        if not text or not isinstance(text, str):
            return ""

        # Lowercase
        text = text.lower()
        # Remove punctuation
        text = text.translate(str.maketrans("", "", string.punctuation))
        # Remove digits
        text = re.sub(r"\d+", "", text)
        # Remove extra whitespace
        tokens = text.split()
        
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stopwords]

        return " ".join(tokens)

    def tokenize(self, text: str) -> List[str]:
        """Splits cleaned text into tokens."""
        return self.clean_text(text).split()
