"""Building the lines of the word statistics report."""

from stats import (
    average_word_length,
    count_characters,
    count_lines,
    count_unique_words,
    count_words,
    count_words_appearing_once,
    extract_words,
    top_words,
)


def build_report(text: str) -> list[str]:
    """Return the report lines for text, in output order."""
    words_list = extract_words(text)
    most_common = top_words(words_list)

    lines = [
        f"Words: {count_words(text)}",
        f"Lines: {count_lines(text)}",
        f"Characters: {count_characters(text)}",
        f"Unique words: {count_unique_words(words_list)}",
        f"Average word length: {average_word_length(words_list):.2f}",
        f"Words appearing exactly once: {count_words_appearing_once(words_list)}",
        "Top 3 words:",
    ]

    if not most_common:
        lines.append("  (no words found)")
    else:
        for word, count in most_common:
            lines.append(f"  {word}: {count}")

    return lines
