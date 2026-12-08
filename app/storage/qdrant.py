from uuid import UUID, uuid5

from qdrant_client import QdrantClient, models

from app.services.chunking import Chunk

COLLECTION_NAME = "document_chunks"


def ensure_collection(client: QdrantClient) -> None:
    if client.collection_exists(COLLECTION_NAME):
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=1536,
            distance=models.Distance.COSINE,
        ),
    )


def store_chunks(
        client: QdrantClient,
        document_id: UUID,
        chunks: list[Chunk],
        vectors: list[list[float]],
) -> None:
    points = [
        models.PointStruct(
            id=str(uuid5(document_id, str(chunk.chunk_index))),
            vector=vector,
            payload={
                "document_id": str(document_id),
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "page_number": chunk.page_number,
            },
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]

    client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)