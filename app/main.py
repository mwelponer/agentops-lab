from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.health import router as health_router
from app.core.config import settings
from app.core.resources import (
    create_database_engine,
    create_redis_client,
)


@asynccontextmanager # a decorator that converts a normal async generator function into an 
# asynchronous context manager—an object that can be entered and exited using the async with statement.
async def lifespan(app: FastAPI): 
    app.state.db_engine = create_database_engine()
    app.state.redis = create_redis_client()

    yield # stops and yields control to the FastAPI application

    await app.state.redis.aclose()
    await app.state.db_engine.dispose()

# In FastAPI, the lifespan parameter expects an async context manager
app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health_router)

# root endpoint
@app.get("/")
async def root():
    return {
        "application": settings.app_name,
        "environment": settings.environment,
        "status": "running",
    }
