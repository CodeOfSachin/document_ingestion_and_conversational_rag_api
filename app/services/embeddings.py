from openai import OpenAI

EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 64


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    vectors: list[list[float]] = []

    with OpenAI() as client:
        for start in range(0, len(texts), BATCH_SIZE):
            response = client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texts[start : start + BATCH_SIZE],
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(item.embedding for item in ordered)

    return vectors
