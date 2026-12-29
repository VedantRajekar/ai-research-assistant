
"""Load PDF, text and Markdown files into heading-text sections."""

import re
from pathlib import Path

SUPPORTED = {".pdf", ".txt", ".md"}

MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.*)$")


def load_sections(path: Path) -> list[tuple[str, str]]:
    """Extract document content while preserving section headings."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    suffix = path.suffix.lower()

    if suffix not in SUPPORTED:
        raise ValueError(
            f"Unsupported document format: {suffix}. "
            f"Supported formats: {', '.join(sorted(SUPPORTED))}"
        )

    # Extract text from PDF pages.
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)

        sections = []

        for index, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()

            if text:
                sections.append((f"page {index}", text))

        return sections

    # Extract Markdown and plain-text sections.
    content = path.read_text(
        encoding="utf-8-sig"
    )

    if suffix == ".txt":
        text = content.strip()

        return [(path.stem, text)] if text else []

    sections = []
    heading = path.stem
    lines = []

    for line in content.splitlines():
        match = MARKDOWN_HEADING.match(line)

        if match:
            section_text = "\n".join(lines).strip()

            if section_text:
                sections.append((heading, section_text))

            heading = match.group(1).strip()
            lines = []

        else:
            lines.append(line)

    section_text = "\n".join(lines).strip()

    if section_text:
        sections.append((heading, section_text))

    return sections
