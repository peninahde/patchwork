"""Word statistics computed from text."""

import re
from collections import Counter


FILLER_WORDS = frozenset({"the", "a", "an", "and", "of", "to", "in"})


def count_words(text: str) -> int:
    """Return the number of whitespace-separated words in text."""
    return len(text.split())


def count_lines(text: str) -> int:
    """Return the number of lines in text."""
    return len(text.splitlines())


def count_characters(text: str) -> int:
    """Return the number of characters in text."""
    return len(text)


def extract_words(text: str) -> list[str]:
    """Return the lowercase words found in text."""
    return re.findall(r"\w+", text.lower())


def remove_filler_words(words: list[str]) -> list[str]:
    """Return words with the filler words left out."""
    return [word for word in words if word not in FILLER_WORDS]


def count_filler_words(words: list[str]) -> int:
    """Return how many filler words occur in words."""
    return sum(1 for word in words if word in FILLER_WORDS)


def count_unique_words(words: list[str]) -> int:
    """Return the number of distinct words."""
    return len(set(words))


def average_word_length(words: list[str]) -> float:
    """Return the mean word length, or 0.0 when there are no words."""
    if not words:
        return 0.0
    return sum(len(word) for word in words) / len(words)


def count_words_appearing_once(words: list[str]) -> int:
    """Return how many words occur exactly once."""
    word_counts = Counter(words)
    return sum(1 for count in word_counts.values() if count == 1)


def top_words(words: list[str], n: int = 3) -> list[tuple[str, int]]:
    """Return the n most common (word, count) pairs."""
    return Counter(words).most_common(n)
