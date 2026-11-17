import re
import sys
from collections import Counter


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


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} <text_file>")
        raise SystemExit(2)

    path = sys.argv[1]

    try:
        with open(path, "r", encoding="utf-8") as file:
            text = file.read()
    except OSError as error:
        print(f"Error reading {path}: {error}")
        raise SystemExit(1)

    words = count_words(text)
    lines = count_lines(text)
    characters = count_characters(text)
    words_list = extract_words(text)

    print(f"Words: {words}")
    print(f"Lines: {lines}")
    print(f"Characters: {characters}")

    print(f"Unique words: {count_unique_words(words_list)}")

    print(f"Average word length: {average_word_length(words_list):.2f}")

    print(f"Words appearing exactly once: {count_words_appearing_once(words_list)}")

    print("Top 3 words:")
    most_common = top_words(words_list)
    if not most_common:
        print("  (no words found)")
    else:
        for word, count in most_common:
            print(f"  {word}: {count}")


if __name__ == "__main__":
    main()
