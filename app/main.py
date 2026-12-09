import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from qdrant_client import QdrantClient

from app.routes.documents import router as documents_router
from app.storage.qdrant import ensure_collection
from app.storage.sqlite import init_metadata_db

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_metadata_db()
    client = QdrantClient(url=os.environ["QDRANT_URL"])
    try:
        ensure_collection(client)
        app.state.qdrant = client
        yield
    finally:
        client.close()

app = FastAPI(title="Document Ingestion API", lifespan=lifespan)
app.include_router(documents_router)