
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.health import router as health_router
from app.core.config import settings
from app.core.resources import (
    create_database_engine,
    create_redis_client,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.db_engine = create_database_engine()
    app.state.redis = create_redis_client()

    yield

    await app.state.redis.aclose()
    await app.state.db_engine.dispose()


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health_router)


@app.get("/")
async def root():
    return {
        "application": settings.app_name,
        "environment": settings.environment,
        "status": "running",
    }
