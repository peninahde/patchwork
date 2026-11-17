"""Unit tests: one small function at a time, on inputs with known answers."""

import pytest

from wordstats import (
    average_word_length,
    count_characters,
    count_lines,
    count_unique_words,
    count_words,
    count_words_appearing_once,
    extract_words,
    top_words,
)

SAMPLE = "the cat sat\non the mat\n"
SAMPLE_WORDS = ["the", "cat", "sat", "on", "the", "mat"]


def test_count_words_splits_on_whitespace():
    assert count_words(SAMPLE) == 6
    assert count_words("one   two\tthree\n") == 3


def test_count_words_empty_text():
    assert count_words("") == 0


def test_count_lines():
    assert count_lines(SAMPLE) == 2
    assert count_lines("no newline at end") == 1


def test_count_characters_includes_newlines():
    assert count_characters(SAMPLE) == 23


def test_extract_words_lowercases_and_drops_punctuation():
    assert extract_words("Hello, world! HELLO.") == ["hello", "world", "hello"]
    assert extract_words(SAMPLE) == SAMPLE_WORDS


def test_count_unique_words():
    assert count_unique_words(SAMPLE_WORDS) == 5


def test_average_word_length():
    # the, cat, sat, on, the, mat -> 17 letters / 6 words
    assert average_word_length(SAMPLE_WORDS) == pytest.approx(17 / 6)


def test_average_word_length_no_words():
    assert average_word_length([]) == 0.0


def test_count_words_appearing_once():
    # cat, sat, on, mat appear once; the appears twice
    assert count_words_appearing_once(SAMPLE_WORDS) == 4


def test_top_words_default_three():
    assert top_words(SAMPLE_WORDS) == [("the", 2), ("cat", 1), ("sat", 1)]


def test_top_words_custom_n():
    assert top_words(SAMPLE_WORDS, n=1) == [("the", 2)]
    assert top_words([], n=3) == []
