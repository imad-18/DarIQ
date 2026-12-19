from qdrant_client import QdrantClient, models

from src.config import (
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_URL,
)

EMBEDDING_MODEL = "sentence-transformers/all-minilm-l6-v2"
VECTOR_SIZE = 384


class VectorStore:
    def __init__(self) -> None:
        self.qdrant = QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY or None,
            cloud_inference=True,
        )
        self.collection_name = QDRANT_COLLECTION

    def ensure_collection(self) -> None:
        if not self.qdrant.collection_exists(self.collection_name):
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                ),
            )
        # Required by Qdrant Cloud for metadata filtering on 'city'
        self.qdrant.create_payload_index(
            collection_name=self.collection_name,
            field_name="city",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    def upsert_chunks(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0

        self.ensure_collection()
        self.qdrant.upload_collection(
            collection_name=self.collection_name,
            vectors=[
                models.Document(text=chunk["text"], model=EMBEDDING_MODEL)
                for chunk in chunks
            ],
            payload=chunks,
            ids=list(range(len(chunks))),
            batch_size=100,
            wait=True,
        )
        return len(chunks)

    def search(self, query: str, limit: int, city: str | None = None) -> list[dict]:
        query_filter = None
        if city and city != "All":
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="city",
                        match=models.MatchValue(value=city),
                    )
                ]
            )

        results = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=models.Document(text=query, model=EMBEDDING_MODEL),
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        ).points
        return [
            {
                "text": r.payload.get("text", ""),
                "page_number": r.payload.get("page_number"),
                "source": r.payload.get("source", "unknown"),
                "source_type": r.payload.get("source_type", "official_report"),
                "city": r.payload.get("city", "National"),
                "neighborhood": r.payload.get("neighborhood", "All"),
                "score": r.score,
            }
            for r in results
        ]
