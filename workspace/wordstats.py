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
    words_list = re.findall(r"\w+", text.lower())

    print(f"Words: {words}")
    print(f"Lines: {lines}")
    print(f"Characters: {characters}")

    unique_words = len(set(words_list))
    print(f"Unique words: {unique_words}")

    if words_list:
        average_length = sum(len(word) for word in words_list) / len(words_list)
    else:
        average_length = 0.0
    print(f"Average word length: {average_length:.2f}")

    word_counts = Counter(words_list)
    top_words = word_counts.most_common(3)

    once_words = sum(1 for count in word_counts.values() if count == 1)
    print(f"Words appearing exactly once: {once_words}")

    print("Top 3 words:")
    if not top_words:
        print("  (no words found)")
    else:
        for word, count in top_words:
            print(f"  {word}: {count}")


if __name__ == "__main__":
    main()
