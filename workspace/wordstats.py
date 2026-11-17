import sys

from report import build_report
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
from textio import read_text

__all__ = [
    "average_word_length",
    "count_characters",
    "count_lines",
    "count_unique_words",
    "count_words",
    "count_words_appearing_once",
    "extract_words",
    "top_words",
    "main",
]


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} <text_file>")
        raise SystemExit(2)

    path = sys.argv[1]

    try:
        text = read_text(path)
    except OSError as error:
        print(f"Error reading {path}: {error}")
        raise SystemExit(1)

    for line in build_report(text):
        print(line)


if __name__ == "__main__":
    main()
