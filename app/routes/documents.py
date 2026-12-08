from pathlib import Path
from typing import Annotated, Literal, Dict

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

router = APIRouter()

@router.post("/documents")
def upload_document(
    file: Annotated[UploadFile, File()],
    chunking_strategy: Annotated[Literal["fixed", "paragraph"], Form()],
) -> Dict[str, str]:
    filename = file.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in {".pdf", ".txt"}:
        raise HTTPException (
            status_code=415,
            detail="Upload a .pdf or .txt file.",
        )

    return {"filename": filename, "chunking_strategy": chunking_strategy}