
"""Dedicated tests for structure-aware document chunking."""

import pytest

from app.rag.chunker import _split_long, chunk_section


def test_empty_input_returns_no_chunks():
    assert chunk_section("") == []
    assert chunk_section("   ") == []


def test_single_short_paragraph():
    text = "This is a short paragraph."

    assert chunk_section(text) == [text]


def test_multiple_paragraphs_preserve_order():
    text = (
        "First paragraph.\n\n"
        "Second paragraph.\n\n"
        "Third paragraph."
    )

    chunks = chunk_section(text, max_chars=25)
    combined = "\n\n".join(chunks)

    assert combined.index("First paragraph") < combined.index(
        "Second paragraph"
    )
    assert combined.index("Second paragraph") < combined.index(
        "Third paragraph"
    )


def test_chunks_respect_maximum_length():
    text = (
        "First paragraph contains some words.\n\n"
        "Second paragraph contains more words.\n\n"
        "Third paragraph contains additional words."
    )

    chunks = chunk_section(text, max_chars=40)

    assert chunks
    assert all(len(chunk) <= 40 for chunk in chunks)


def test_oversized_paragraph_is_split():
    text = (
        "This is the first sentence. "
        "This is the second sentence. "
        "This is the third sentence."
    )

    chunks = chunk_section(text, max_chars=35)

    assert len(chunks) > 1
    assert all(len(chunk) <= 35 for chunk in chunks)


def test_split_long_preserves_sentence_order():
    text = (
        "First sentence. "
        "Second sentence. "
        "Third sentence."
    )

    parts = _split_long(text, max_chars=20)
    combined = " ".join(parts)

    assert combined.index("First sentence") < combined.index(
        "Second sentence"
    )
    assert combined.index("Second sentence") < combined.index(
        "Third sentence"
    )


def test_oversized_word_is_split_without_exceeding_limit():
    text = "A" * 25

    parts = _split_long(text, max_chars=5)

    assert all(len(part) <= 5 for part in parts)


def test_zero_chunk_size_is_rejected():
    with pytest.raises(ValueError):
        chunk_section("Some text", max_chars=0)


def test_negative_chunk_size_is_rejected():
    with pytest.raises(ValueError):
        chunk_section("Some text", max_chars=-5)


def test_empty_paragraphs_are_ignored():
    text = "\n\nFirst paragraph.\n\n\n\nSecond paragraph.\n\n"

    chunks = chunk_section(text)

    assert len(chunks) == 1
    assert "First paragraph." in chunks[0]
    assert "Second paragraph." in chunks[0]
