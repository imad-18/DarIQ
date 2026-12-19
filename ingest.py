from pathlib import Path

from src.config import validate_ingest_config
from src.csv_processor import load_and_process_kaggle_csv
from src.pdf_processor import process_pdf
from src.vector_store import VectorStore


def main() -> None:
    validate_ingest_config()
    all_chunks: list[dict] = []

    # 1. Process all PDFs in data/ and normalize to the unified schema
    pdf_files = sorted(Path("data").glob("*.pdf"))
    for pdf_path in pdf_files:
        print(f"1. Processing PDF: {pdf_path.name}...")
        doc_chunks = process_pdf(pdf_path)
        for chunk in doc_chunks:
            all_chunks.append({
                "text": chunk.text,
                "page_number": chunk.page_number,
                "source": pdf_path.name,
                "source_type": "official_report",
                "city": "National",
                "neighborhood": "All",
            })
        print(f"   -> Normalized {len(doc_chunks)} chunks from {pdf_path.name}")

    # 2. Load and process Kaggle real estate CSV
    print("2. Processing Kaggle Moroccan real estate dataset...")
    csv_chunks = load_and_process_kaggle_csv()
    all_chunks.extend(csv_chunks)

    # 3. Embed and upload unified chunks to Qdrant Cloud
    print(f"3. Embedding and uploading {len(all_chunks)} total chunks to Qdrant...")
    store = VectorStore()
    uploaded = store.upsert_chunks(all_chunks)
    print(f"Ingestion complete! Uploaded {uploaded} points to '{store.collection_name}'.")


if __name__ == "__main__":
    main()
