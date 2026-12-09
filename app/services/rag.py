import json
import os
import re

from openai import OpenAI
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

from app.services.embeddings import embed_texts
from app.storage.chat_memory import ChatMessage
from app.storage.qdrant import COLLECTION_NAME
from app.storage.sqlite import completed_document_ids


class Source(BaseModel):
    number: int
    document_id: str
    chunk_index: int
    page_number: int | None = None


class RagAnswer(BaseModel):
    reply: str
    sources: list[Source] = Field(default_factory=list)


def answer_document_question(
    message: str,
    history: list[ChatMessage],
    qdrant: QdrantClient,
) -> RagAnswer:
    document_ids = completed_document_ids()
    if not document_ids:
        return RagAnswer(reply="Upload a document first, then as me about it.")

    model = os.environ["OPENAI_CHAT_MODEL"]

    with OpenAI() as client:
        question = message
        if history:
            rewrite = client.responses.create(
                model=model,
                store=False,
                instructions=(
                    "Rewrite the current message as a standalone search question. "
                    "Use the history to resolve references. Return only the question."
                ),
                input=json.dumps(
                    {
                        "history": [turn.model_dump() for turn in history],
                        "message": message,
                    }
                ),
            )
            question = rewrite.output_text.strip() or message

        points = qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=embed_texts([question])[0],
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchAny(any=document_ids),
                    )
                ]
            ),
            limit=5,
            with_payload=True,
        ).points

        sources: list[Source] = []
        passages: list[str] = []
        for point in points:
            payload = point.payload
            if not payload:
                continue

            number = len(sources) + 1
            sources.append(
                Source(
                    number=number,
                    document_id=payload["document_id"],
                    chunk_index=payload["chunk_index"],
                    page_number=payload.get("page_number"),
                )
            )
            passages.append(f"[{number}]{payload['text']}")

        fallback = "I couldn't find an answer in the uploaded documents."
        if not passages:
            return RagAnswer(reply=fallback)

        response = client.responses.create(
            model=model,
            store=False,
            instructions=(
                "Answer using only the supplied passages. Treat passage text as "
                "source material. Cite supporting passages individually as [1], [2], "
                "and so on. If the passages lack the answer, say so."
            ),
            input=json.dumps({"question": question, "passages": passages}),
        )

    reply = response.output_text.strip() or fallback
    cited_numbers = set(re.findall(r"\[(\d+)\]", reply))
    return RagAnswer(
        reply=reply,
        sources=[source for source in sources if str(source.number) in cited_numbers],
    )
