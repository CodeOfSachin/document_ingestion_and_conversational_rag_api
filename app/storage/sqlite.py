from pathlib import Path
from uuid import UUID

from sqlalchemy import CheckConstraint, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

DB_PATH = Path("data/documents.db")
engine = create_engine(f"sqlite:///{DB_PATH.as_posix()}")
SessionFactory = sessionmaker(engine)

class Base(DeclarativeBase):
    pass

class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("status IN ('processing', 'completed', 'failed')"),
    )

    document_id: Mapped[str] = mapped_column(primary_key=True)
    filename: Mapped[str]
    file_type: Mapped[str]
    chunking_strategy: Mapped[str]
    chunk_count: Mapped[int] = mapped_column(server_default="0")
    status: Mapped[str] = mapped_column(server_default="processing")
    created_at: Mapped[str] = mapped_column(
        server_default=func.current_timestamp()
    )

def init_metadata_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)


def insert_document(
        document_id: UUID,
        filename: str,
        file_type: str,
        chunking_strategy: str,
) -> None:
    with SessionFactory.begin() as session:
        session.add(
            Document(
                document_id=str(document_id),
                filename=filename,
                file_type=file_type,
                chunking_strategy=chunking_strategy,
            )
        )


def update_ingestion_status(
        document_id: UUID, status: str, chunk_count: int = 0
) -> None:
    with SessionFactory.begin() as session:
        document = session.get(Document, str(document_id))
        if document is None:
            raise LookupError(f"Document {document_id} was not found")

        document.status = status
        document.chunk_count = chunk_count

def completed_document_ids() -> list[str]:
    statement = select(Document.document_id).where(
        Document.status == "completed"
    )
    with SessionFactory() as session:
        return list(session.scalars(statement))