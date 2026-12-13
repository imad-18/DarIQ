from collections.abc import Iterable

from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.config import (
    EMBEDDING_MODEL,
    GEMINI_API_KEY,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_URL,
)
from src.pdf_processor import DocumentChunk


class VectorStore:
    def __init__(self) -> None:
        self.gemini = genai.Client(api_key=GEMINI_API_KEY)
        self.qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None)
        self.collection_name = QDRANT_COLLECTION

    def embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        text_list = [text for text in texts if text.strip()]
        if not text_list:
            return []

        response = self.gemini.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text_list,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        return [embedding.values for embedding in response.embeddings]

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

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0

        vectors = self.embed_texts(chunk.text for chunk in chunks)
        if not vectors:
            return 0

        self.ensure_collection(len(vectors[0]))
        points = [
            PointStruct(
                id=chunk.chunk_index,
                vector=vector,
                payload={
                    "text": chunk.text,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]

        batch_size = 100
        for start in range(0, len(points), batch_size):
            self.qdrant.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
            )
        return len(points)

    def search(self, query: str, limit: int) -> list[dict]:
        query_vector = self.embed_query(query)
        results = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
        ).points
        return [
            {
                "text": result.payload.get("text", ""),
                "page_number": result.payload.get("page_number"),
                "score": result.score,
            }
            for result in results
        ]
