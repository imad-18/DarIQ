from pathlib import Path

from src.config import validate_ingest_config
from src.pdf_processor import process_pdf
from src.vector_store import VectorStore


PDF_PATH = Path(__file__).resolve().parent / "data" / "book.pdf"


def main() -> None:
    validate_ingest_config()
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    print(f"Processing {PDF_PATH.name}...")
    chunks = process_pdf(PDF_PATH)
    print(f"Created {len(chunks)} chunks")

    store = VectorStore()
    indexed = store.upsert_chunks(chunks)
    print(f"Indexed {indexed} chunks into '{store.collection_name}'")


if __name__ == "__main__":
    main()
