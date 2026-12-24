"""DuckDB vector store with incremental ingestion and noise filtering."""
import hashlib
from pathlib import Path

import duckdb

from app.config import Settings
from app.rag.chunker import chunk_section
from app.rag.embedder import build_embedder, tokens
from app.rag.loader import SUPPORTED, load_sections
from app.schemas import Chunk


class KnowledgeBase:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.embedder = build_embedder(settings.embedder)
        self.con = duckdb.connect(settings.db_path)
        self.con.execute("CREATE TABLE IF NOT EXISTS documents(source VARCHAR PRIMARY KEY, hash VARCHAR)")
        self.con.execute(
            "CREATE TABLE IF NOT EXISTS chunks(source VARCHAR, position INTEGER, heading VARCHAR, "
            f"text VARCHAR, embedding FLOAT[{self.embedder.dim}])")

    def ingest(self) -> dict:
        """Embed only new or changed files and drop deleted ones."""
        folder = Path(self.settings.knowledge_dir)
        files = {p.relative_to(folder).as_posix(): p for p in sorted(folder.rglob("*"))
                 if p.suffix.lower() in SUPPORTED}
        known = dict(self.con.execute("SELECT source, hash FROM documents").fetchall())
        report = {"added": [], "unchanged": [], "removed": sorted(set(known) - set(files))}
        for source in report["removed"]:
            self._delete(source)

        for source, path in files.items():
            digest = hashlib.sha256(self.embedder.name.encode() + path.read_bytes()).hexdigest()
            if known.get(source) == digest:
                report["unchanged"].append(source)
                continue
            rows = [(heading, piece) for heading, text in load_sections(path)
                    for piece in chunk_section(text)]
            # Heading is embedded with the text so short chunks keep their topic.
            vectors = self.embedder.embed_documents([f"{h}\n{t}" for h, t in rows]) if rows else []
            self.con.execute("BEGIN")
            self._delete(source)
            for i, ((heading, text), vector) in enumerate(zip(rows, vectors)):
                self.con.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                                 [source, i, heading, text, vector])
            self.con.execute("INSERT INTO documents VALUES (?, ?)", [source, digest])
            self.con.execute("COMMIT")
            report["added"].append(source)
        return report

    def _delete(self, source: str) -> None:
        self.con.execute("DELETE FROM chunks WHERE source = ?", [source])
        self.con.execute("DELETE FROM documents WHERE source = ?", [source])

    def search(self, query: str, top_k: int | None = None) -> list[Chunk]:
        """Cosine search, an absolute floor, a keyword boost, then a relative cutoff."""
        top_k = top_k or self.settings.top_k
        rows = self.con.cursor().execute(
            f"SELECT source, heading, text, array_cosine_similarity(embedding, ?::FLOAT[{self.embedder.dim}]) AS s "
            "FROM chunks ORDER BY s DESC LIMIT ?",
            [self.embedder.embed_query(query), top_k * 3]).fetchall()
        words = set(tokens(query))
        hits = []
        for source, heading, text, similarity in rows:
            if similarity < self.settings.min_score:
                continue
            overlap = len(words & set(tokens(f"{heading} {text}"))) / (len(words) or 1)
            hits.append(Chunk(source=source, heading=heading, text=text,
                              score=round(similarity + 0.1 * overlap, 3)))
        hits.sort(key=lambda c: c.score or 0, reverse=True)
        if hits:
            floor = hits[0].score - self.settings.relative_margin
            hits = [c for c in hits if c.score >= floor]
        return hits[:top_k]

    def catalog(self) -> dict[str, list[str]]:
        """Document name -> section headings and short content previews."""
        rows = self.con.cursor().execute(
            """
            SELECT source, heading, text
            FROM chunks
            ORDER BY source, position
            """
        ).fetchall()

        result: dict[str, list[str]] = {}

        for source, heading, text in rows:
            preview = " ".join(text.split())[:180]
            entry = f"{heading}: {preview}"

            if entry not in result.setdefault(source, []):
                result[source].append(entry)

        return result


    def section(self, source: str, heading: str) -> str:
        rows = self.con.cursor().execute(
            "SELECT text FROM chunks WHERE source = ? AND lower(heading) = lower(?) ORDER BY position",
            [source, heading]).fetchall()
        return "\n\n".join(r[0] for r in rows)
