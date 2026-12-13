from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from src.config import CHUNK_OVERLAP, CHUNK_SIZE


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    page_number: int
    chunk_index: int


def extract_text_by_page(pdf_path: str | Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(pdf_path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((page_number, text))
    return pages


def chunk_text(
    text: str,
    page_number: int,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    start_index: int = 0,
) -> list[DocumentChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(
            DocumentChunk(
                text=text[start:end].strip(),
                page_number=page_number,
                chunk_index=start_index + len(chunks),
            )
        )
        if end == len(text):
            break
        start = end - overlap
    return chunks


def process_pdf(
    pdf_path: str | Path,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    chunks = []
    chunk_index = 0
    for page_number, text in extract_text_by_page(pdf_path):
        page_chunks = chunk_text(
            text,
            page_number,
            chunk_size=chunk_size,
            overlap=overlap,
            start_index=chunk_index,
        )
        chunks.extend(page_chunks)
        chunk_index += len(page_chunks)
    return chunks
