import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from qdrant_client import QdrantClient

from redis import Redis

from app.routes.documents import router as documents_router
from app.storage.qdrant import ensure_collection
from app.storage.sqlite import init_metadata_db
from app.routes.chat import router as chat_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    """ Initialize shared storage clients before serving requests and close them on shutdown. """
    init_metadata_db()
    client = QdrantClient(url=os.environ["QDRANT_URL"])
    try:
        ensure_collection(client)
        app.state.qdrant = client
        with Redis.from_url(
            os.environ["REDIS_URL"], decode_responses=True
        ) as redis_client:
            app.state.redis = redis_client
            yield
    finally:
        client.close()

app = FastAPI(title="Document Ingestion API", lifespan=lifespan)
app.include_router(documents_router)
app.include_router(chat_router)