from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession


# This dependency creates one session per request and closes it afterwards.
# The route itself will control the transaction.
async def get_db_session(
    request: Request,
) -> AsyncIterator[AsyncSession]:
    session_factory = request.app.state.session_factory

    async with session_factory() as session:
        yield session
