from pathlib import Path
from pypdf.errors import PdfReadError
from typing import Annotated, Literal, Dict

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.services.extraction import extract_text

router = APIRouter()

@router.post("/documents")
def upload_document(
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

    return {
        "filename": filename,
        "chunking_strategy": chunking_strategy,
        "character_count": sum(len(block.text) for block in blocks),
    }
    