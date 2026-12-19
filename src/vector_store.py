import time
from collections.abc import Iterable

from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from src.config import (
    EMBEDDING_MODEL,
    GEMINI_API_KEY,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_URL,
)


class VectorStore:
    def __init__(self) -> None:
        self.gemini = genai.Client(api_key=GEMINI_API_KEY)
        self.qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None)
        self.collection_name = QDRANT_COLLECTION

    def embed_texts(self, texts: Iterable[str], batch_size: int = 20) -> list[list[float]]:
        text_list = [text for text in texts if text.strip()]
        if not text_list:
            return []

        all_embeddings: list[list[float]] = []
        for start in range(0, len(text_list), batch_size):
            batch = text_list[start : start + batch_size]
            response = self.gemini.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            all_embeddings.extend(embedding.values for embedding in response.embeddings)
            # Gentle pause to stay safely within Gemini free-tier rate limits
            if start + batch_size < len(text_list):
                time.sleep(0.5)
        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        response = self.gemini.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=query,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        return response.embeddings[0].values

    def ensure_collection(self, vector_size: int) -> None:
        if self.qdrant.collection_exists(self.collection_name):
            return
        self.qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    def upsert_chunks(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0

        vectors = self.embed_texts(chunk["text"] for chunk in chunks)
        if not vectors:
            return 0

        self.ensure_collection(len(vectors[0]))
        points = [
            PointStruct(
                id=idx,
                vector=vector,
                payload={
                    "text": chunk["text"],
                    "page_number": chunk.get("page_number"),
                    "source": chunk.get("source", "unknown"),
                    "source_type": chunk.get("source_type", "official_report"),
                    "city": chunk.get("city", "National"),
                    "neighborhood": chunk.get("neighborhood", "All"),
                },
            )
            for idx, (chunk, vector) in enumerate(zip(chunks, vectors))
        ]

        batch_size = 100
        for start in range(0, len(points), batch_size):
            self.qdrant.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
            )
        return len(points)

    def search(self, query: str, limit: int, city: str | None = None) -> list[dict]:
        query_vector = self.embed_query(query)
        query_filter = None
        if city and city != "All":
            query_filter = Filter(
                must=[FieldCondition(key="city", match=MatchValue(value=city))]
            )

        results = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        ).points
        return [
            {
                "text": result.payload.get("text", ""),
                "page_number": result.payload.get("page_number"),
                "source": result.payload.get("source", "unknown"),
                "source_type": result.payload.get("source_type", "official_report"),
                "city": result.payload.get("city", "National"),
                "neighborhood": result.payload.get("neighborhood", "All"),
                "score": result.score,
            }
            for result in results
        ]
