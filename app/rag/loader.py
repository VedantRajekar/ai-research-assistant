"""Load PDF, text and markdown files into (heading, text) sections."""
import re
from pathlib import Path

SUPPORTED = {".pdf", ".txt", ".md"}


def load_sections(path: Path) -> list[tuple[str, str]]:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        pages = PdfReader(path).pages
        return [(f"page {i}", text) for i, page in enumerate(pages, 1)
                if (text := (page.extract_text() or "").strip())]

    sections, heading, lines = [], path.stem, []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"#{1,6}\s+(.*)", line) if path.suffix.lower() == ".md" else None
        if match:
            sections.append((heading, "\n".join(lines).strip()))
            heading, lines = match.group(1).strip(), []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines).strip()))
    return [(h, t) for h, t in sections if t]
