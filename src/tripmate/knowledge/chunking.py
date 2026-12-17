"""Turn the destination files into labelled chunks, one per topic section."""

import re
from dataclasses import dataclass
from pathlib import Path

from tripmate.errors import ConfigError

# The embedding model reads at most 256 tokens, so longer sections are split.
MAX_CHUNK_CHARS = 900

_TITLE = re.compile(r"^DESTINATION GUIDE:\s*([^,]+)")
_HEADING = re.compile(r"^[A-Z][A-Z &]+$")


@dataclass(frozen=True)
class Chunk:
    city: str
    topic: str
    body: str

    @property
    def text(self) -> str:
        """Chunk with its label, so it still makes sense outside its file."""
        return f"[{self.city} | {self.topic}] {self.body}"


def load_chunks(data_dir: Path) -> list[Chunk]:
    chunks = [
        chunk
        for path in sorted(data_dir.glob("*.txt"))
        for chunk in parse_guide(path.read_text(encoding="utf-8-sig"))
    ]
    if not chunks:
        raise ConfigError(f"No destination guides (.txt) found in '{data_dir}'.")
    return chunks


def parse_guide(text: str) -> list[Chunk]:
    """Parse the data pack format: a title line, then ALL-CAPS section headings.

    Text before the first heading (the title and disclaimer) is not indexed, and a
    file without a title line (the pack's README) yields nothing.
    """
    city, topic = "", ""
    body: list[str] = []
    chunks: list[Chunk] = []

    def flush() -> None:
        if city and topic:
            section = "\n".join(body).strip()
            chunks.extend(Chunk(city, topic, part) for part in _split(section))
        body.clear()

    for line in (raw.strip() for raw in text.splitlines()):
        if title := _TITLE.match(line):
            flush()
            city, topic = title[1].strip().title(), ""
        elif _HEADING.match(line):
            flush()
            topic = line.title()
        else:
            body.append(line)
    flush()
    return chunks


def _split(section: str) -> list[str]:
    """Pack whole sentences and lines into parts of at most MAX_CHUNK_CHARS."""
    parts: list[str] = []
    for piece in re.split(r"(?<=[.!?])\s+|\n+", section):
        piece = piece.strip()
        if not piece:
            continue
        if parts and len(parts[-1]) + 1 + len(piece) <= MAX_CHUNK_CHARS:
            parts[-1] += " " + piece
        else:
            parts.append(piece)
    return parts
