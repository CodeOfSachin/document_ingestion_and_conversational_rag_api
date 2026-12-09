from pathlib import Path
from pypdf.errors import PdfReadError
from typing import Annotated, Literal, Dict
from uuid import uuid4

from openai import APIError

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, Request

from app.services.extraction import extract_text
from app.services.chunking import ChunkingStrategy, chunk_document
from app.services.embeddings import embed_texts
from app.storage.qdrant import store_chunks
from app.storage.sqlite import insert_document, update_ingestion_status

import logging

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/documents", status_code=201)
def upload_document(
    request: Request,
    file: Annotated[UploadFile, File()],
    chunking_strategy: Annotated[Literal["fixed", "paragraph"], Form()],
) -> Dict[str, str | int]:

    filename = file.filename or ""
    extension = Path(filename).suffix.lower()
    
    if extension not in {".pdf", ".txt"}:
        raise HTTPException (
            status_code=415,
            detail="Upload a .pdf or .txt file.",
        )
    
    try: 
        blocks = extract_text(file.file, extension)

    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=422,
            detail="The TXT file must use UTF-8 encoding.",
        ) from exc

    except PdfReadError as exc:
        raise HTTPException(
            status_code=422,
            detail="Could not read the PDF. Use a valid, unlocked PDF.",
        ) from exc

    if not blocks:
        raise HTTPException(
            status_code=422,
            detail="The file contains no extractable text.",
        )

    chunks = chunk_document(blocks, chunking_strategy)

    document_id = uuid4()
    insert_document(
        document_id, filename, extension.lstrip("."), chunking_strategy
    )

    try:
        vectors = embed_texts([chunk.text for chunk in chunks])
        store_chunks(request.app.state.qdrant, document_id, chunks, vectors)
        update_ingestion_status(document_id, "completed", len(chunks))
    except Exception as exc:
        update_ingestion_status(document_id, "failed")

        if isinstance(exc, APIError):
            logger.error(
                "OpenAI embedding failed (error=%s status=%s code=%s request_id=%s)",
                type(exc).__name__,
                getattr(exc, "status_code", None),
                exc.code,
                getattr(exc, "request_id", None)
            )
            raise HTTPException(
                status_code=502,
                detail="OpenAI could not generate embeddings.",
            ) from exc

        raise

    
    return {
        "filename": filename,
        "chunking_strategy": chunking_strategy,
        "character_count": sum(len(block.text) for block in blocks),
        "chunk_count": len(chunks),
        "first_chunk_character_count": len(chunks[0].text) if chunks else 0,
        "embedding_count": len(vectors),
        "embedding_dimensions": len(vectors[0]) if vectors else 0,
        "document_id": str(document_id),
    }
    