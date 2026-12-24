"""Structure-aware chunking: stay inside a section, split on paragraphs."""
import re


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Break an oversized paragraph on sentence ends, then hard-wrap as a last resort."""
    parts, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        while len(sentence) > max_chars:
            parts.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + len(sentence) + 1 > max_chars:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    return parts + ([current] if current else [])


def chunk_section(text: str, max_chars: int = 700) -> list[str]:
    units = [u for p in re.split(r"\n\s*\n", text) if p.strip()
             for u in _split_long(p.strip(), max_chars)]
    chunks, current = [], []
    for unit in units:
        if current and sum(map(len, current)) + len(unit) > max_chars:
            chunks.append("\n\n".join(current))
            # one-unit overlap keeps context across the boundary when it is small
            current = [current[-1]] if len(current[-1]) <= max_chars // 3 else []
        current.append(unit)
    if current:
        chunks.append("\n\n".join(current))
    return chunks
