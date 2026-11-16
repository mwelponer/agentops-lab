from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.core.config import settings
from app.core.resources import (
    create_database_engine,
    create_redis_client,
)
from app.db.session import create_session_factory
from app.rag.embeddings import EmbeddingService
from app.rag.ingestion.service import IngestionService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.db_engine = create_database_engine()
    app.state.redis = create_redis_client()

    app.state.session_factory = create_session_factory(app.state.db_engine)

    app.state.embedding_service = EmbeddingService()
    app.state.ingestion_service = IngestionService(app.state.embedding_service)

    yield

    await app.state.redis.aclose()
    await app.state.db_engine.dispose()


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(documents_router)


@app.get("/")
async def root():
    return {
        "application": settings.app_name,
        "environment": settings.environment,
        "status": "running",
    }
