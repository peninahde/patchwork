"""Building the lines of the word statistics report."""

from stats import (
    average_word_length,
    count_characters,
    count_filler_words,
    count_lines,
    count_unique_words,
    count_words,
    count_words_appearing_once,
    extract_words,
    remove_filler_words,
    top_words,
)


def build_report(text: str, ignore_filler: bool = False) -> list[str]:
    """Return the report lines for text, in output order."""
    words_list = extract_words(text)
    if ignore_filler:
        counted_words = remove_filler_words(words_list)
    else:
        counted_words = words_list

    most_common = top_words(counted_words)
    lines = [
        f"Words: {count_words(text)}",
        f"Lines: {count_lines(text)}",
        f"Characters: {count_characters(text)}",
        f"Unique words: {count_unique_words(counted_words)}",
    ]

    if ignore_filler:
        lines.append(f"Filler words skipped: {count_filler_words(words_list)}")

    lines += [
        f"Average word length: {average_word_length(words_list):.2f}",
        f"Words appearing exactly once: {count_words_appearing_once(counted_words)}",
        "Top 3 words:",
    ]

    if not most_common:
        lines.append("  (no words found)")
    else:
        for word, count in most_common:
            lines.append(f"  {word}: {count}")

    return lines
