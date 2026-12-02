"""Document loading and chunking.

Supported formats: Markdown/plain text, PDF (via pypdf) and Word .docx (via python-docx).
Each chunk keeps its source file, section heading and page number so that answers can cite
exactly where they come from.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".docx"}


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    section: str
    page: int | None
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Block:
    section: str
    page: int | None
    text: str


def _blocks_from_markdown(text: str, page: int | None = None) -> list[_Block]:
    blocks: list[_Block] = []
    section = ""
    buffer: list[str] = []

    def flush() -> None:
        paragraph = " ".join(line.strip() for line in buffer).strip()
        if paragraph:
            blocks.append(_Block(section, page, paragraph))
        buffer.clear()

    for line in text.splitlines():
        heading = re.match(r"^\s{0,3}#{1,6}\s+(.*)$", line)
        if heading:
            flush()
            section = heading.group(1).strip()
        elif not line.strip():
            flush()
        else:
            buffer.append(line)
    flush()
    return blocks


def _load_pdf(path: Path) -> list[_Block]:
    from pypdf import PdfReader

    blocks: list[_Block] = []
    for number, page in enumerate(PdfReader(str(path)).pages, start=1):
        blocks.extend(_blocks_from_markdown(page.extract_text() or "", page=number))
    return blocks


def _load_docx(path: Path) -> list[_Block]:
    import docx

    blocks: list[_Block] = []
    section = ""
    for paragraph in docx.Document(str(path)).paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        if paragraph.style is not None and paragraph.style.name.lower().startswith("heading"):
            section = text
        else:
            blocks.append(_Block(section, None, text))
    return blocks


def load_blocks(path: Path) -> list[_Block]:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return _blocks_from_markdown(path.read_text(encoding="utf-8"))
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def chunk_blocks(source: str, blocks: list[_Block], max_words: int = 120) -> list[Chunk]:
    """Merge consecutive paragraphs of the same section until ~max_words.

    The section title is prepended to the chunk text: it carries a lot of meaning
    ("Frais de retour") that the paragraph itself may not repeat.
    """
    chunks: list[Chunk] = []
    current: list[_Block] = []

    def emit() -> None:
        if not current:
            return
        first = current[0]
        body = " ".join(b.text for b in current)
        text = f"{first.section}. {body}" if first.section else body
        chunks.append(Chunk(f"{source}#{len(chunks)}", source, first.section, first.page, text))
        current.clear()

    for block in blocks:
        same_place = current and block.section == current[0].section and block.page == current[0].page
        words = sum(len(b.text.split()) for b in current) + len(block.text.split())
        if current and (not same_place or words > max_words):
            emit()
        current.append(block)
    emit()
    return chunks


def load_documents(directory: Path, max_words: int = 120) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS and path.is_file():
            chunks.extend(chunk_blocks(path.name, load_blocks(path), max_words=max_words))
    return chunks
