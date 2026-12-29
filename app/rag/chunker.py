
"""Structure-aware chunking: stay inside a section, split on paragraphs."""

import re


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Split oversized paragraphs while preserving original text order."""

    if max_chars < 1:
        raise ValueError("max_chars must be at least 1.")

    sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())

    parts = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        # Split oversized sentences into word-based fragments.
        fragments = []

        if len(sentence) <= max_chars:
            fragments = [sentence]
        else:
            words = sentence.split()
            fragment = ""

            for word in words:
                # Hard-wrap individual words that exceed the limit.
                if len(word) > max_chars:
                    if fragment:
                        fragments.append(fragment)
                        fragment = ""

                    fragments.extend(
                        word[index:index + max_chars]
                        for index in range(0, len(word), max_chars)
                    )
                    continue

                candidate = f"{fragment} {word}".strip()

                if fragment and len(candidate) > max_chars:
                    fragments.append(fragment)
                    fragment = word
                else:
                    fragment = candidate

            if fragment:
                fragments.append(fragment)

        # Preserve the original order when combining sentences.
        for fragment in fragments:
            candidate = f"{current} {fragment}".strip()

            if current and len(candidate) > max_chars:
                parts.append(current)
                current = fragment
            else:
                current = candidate

    if current:
        parts.append(current)

    return parts


def chunk_section(text: str, max_chars: int = 700) -> list[str]:
    """Split a section into bounded chunks with small contextual overlap."""

    if max_chars < 1:
        raise ValueError("max_chars must be at least 1.")

    if not text or not text.strip():
        return []

    units = [
        unit
        for paragraph in re.split(r"\n\s*\n", text.strip())
        if paragraph.strip()
        for unit in _split_long(paragraph.strip(), max_chars)
    ]

    chunks = []
    current = []

    for unit in units:
        candidate = "\n\n".join(current + [unit])

        if current and len(candidate) > max_chars:
            chunks.append("\n\n".join(current))

            previous = current[-1]

            # Preserve one-unit overlap only when it fits with
            # the next unit inside the maximum chunk length.
            if (
                len(previous) <= max_chars // 3
                and len(previous) + 2 + len(unit) <= max_chars
            ):
                current = [previous]
            else:
                current = []

        current.append(unit)

    if current:
        chunks.append("\n\n".join(current))

    return chunks
