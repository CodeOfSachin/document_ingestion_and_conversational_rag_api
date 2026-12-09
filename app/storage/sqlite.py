import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import UUID

DB_PATH = Path("data/documents.db")

def init_metadata_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS documents (
            document_id TEXT PRIMARY KEY NOT NULL,
            filename TEXT NOT NULL,
            file_type TEXT NOT NULL,
            chunking_strategy TEXT NOT NULL,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'processing'
                CHECK (status IN ('processing', 'completed', 'failed')),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
""")


def insert_document(
        document_id: UUID,
        filename: str,
        file_type: str,
        chunking_strategy: str,
) -> None:
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.execute(
            """
            INSERT INTO documents
                (document_id, filename, file_type, chunking_strategy)
            VALUES (?, ?, ?, ?)
            """, 
            (str(document_id), filename, file_type, chunking_strategy),
        )


def update_ingestion_status(
        document_id: UUID, status: str, chunk_count: int = 0
) -> None:
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.execute(
            """
            UPDATE documents SET status = ?, chunk_count = ?
            WHERE document_id = ?
            """,
            (status, chunk_count, str(document_id)),
        )