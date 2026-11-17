import sys

from report import build_report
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
from textio import read_text

__all__ = [
    "average_word_length",
    "count_characters",
    "count_filler_words",
    "count_lines",
    "count_unique_words",
    "count_words",
    "count_words_appearing_once",
    "extract_words",
    "remove_filler_words",
    "top_words",
    "main",
]


def main() -> None:
    args = sys.argv[1:]
    ignore_filler = "--ignore-filler" in args
    positional = [arg for arg in args if arg != "--ignore-filler"]

    if len(positional) != 1:
        print(f"Usage: python {sys.argv[0]} <text_file>")
        raise SystemExit(2)

    path = positional[0]

    try:
        text = read_text(path)
    except OSError as error:
        print(f"Error reading {path}: {error}")
        raise SystemExit(1)

    for line in build_report(text, ignore_filler=ignore_filler):
        print(line)


if __name__ == "__main__":
    main()
