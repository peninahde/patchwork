import re
import sys
from collections import Counter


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

    words = len(text.split())
    lines = len(text.splitlines())
    characters = len(text)

    print(f"Words: {words}")
    print(f"Lines: {lines}")
    print(f"Characters: {characters}")

    word_counts = Counter(re.findall(r"\w+", text.lower()))
    top_words = word_counts.most_common(3)

    print("Top 3 words:")
    if not top_words:
        print("  (no words found)")
    else:
        for word, count in top_words:
            print(f"  {word}: {count}")


if __name__ == "__main__":
    main()
