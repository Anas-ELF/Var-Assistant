"""Read the IFAB Laws of the Game PDF and cut Laws 1-17 into passages."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import FIRST_LAW, FIRST_LAW_PAGE, LAST_LAW, LAST_LAW_PAGE

# header of each page, e.g. "Law 12 | Fouls and Misconduct"
LAW_HEADER = re.compile(r"Law (\d+)\s*\|\s*([^\n]+)")


@dataclass(frozen=True)
class Page:
    number: int  # PDF page, not the printed number
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    law: int
    title: str
    page: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def read_pdf_pages(pdf_path: str | Path) -> list[Page]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    return [Page(i, (page.extract_text() or "").strip()) for i, page in enumerate(reader.pages, start=1)]


def law_pages(pages: list[Page]) -> list[tuple[Page, int, str]]:
    """Pages of Laws 1-17 with their Law; a page without a header continues the previous Law."""
    kept: list[tuple[Page, int, str]] = []
    current: tuple[int, str] | None = None
    for page in pages:
        if page.number > LAST_LAW_PAGE:
            break
        match = LAW_HEADER.search(page.text)
        if match:
            number = int(match.group(1))
            current = (number, match.group(2).strip()) if FIRST_LAW <= number <= LAST_LAW else None
        if current and page.number >= FIRST_LAW_PAGE and len(page.text) > 50:
            kept.append((page, *current))
    return kept


def build_chunks(pages: list[Page], chunk_words: int = 120, overlap: int = 30) -> list[Chunk]:
    """Cut every Law page into passages of ``chunk_words`` words that overlap by ``overlap``."""
    if not 0 <= overlap < chunk_words:
        raise ValueError("overlap must be >= 0 and smaller than chunk_words")
    chunks: list[Chunk] = []
    for page, law, title in law_pages(pages):
        words = page.text.split()
        start = 0
        while start < len(words):
            text = " ".join(words[start : start + chunk_words])
            chunks.append(Chunk(len(chunks), law, title, page.number, text))
            if start + chunk_words >= len(words):
                break
            start += chunk_words - overlap
    return chunks


def law_by_page(chunks: list[Chunk]) -> dict[int, int]:
    """Map each PDF page of the corpus to its Law number (used to check citations)."""
    return {chunk.page: chunk.law for chunk in chunks}


def full_laws_text(pages: list[Page]) -> str:
    """Laws 1-17 with a 'PDF page N' tag per page, so the model cites PDF pages, not printed ones."""
    return "\n\n".join(f"PDF page {page.number}\n{page.text}" for page, _, _ in law_pages(pages))
