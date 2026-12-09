from __future__ import annotations

import asyncio

from alembic import context
from rag_adapters.db.models import Base
from rag_core.config import get_settings
from sqlalchemy.ext.asyncio import create_async_engine

target_metadata = Base.metadata


def _do_run(connection) -> None:  # type: ignore[no-untyped-def]
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def _run_async() -> None:
    # Migrations run as the table OWNER; the app connects as a separate non-owner role.
    engine = create_async_engine(get_settings().database_admin_url)
    async with engine.connect() as conn:
        await conn.run_sync(_do_run)
        await conn.commit()
    await engine.dispose()


if context.is_offline_mode():
    context.configure(url=get_settings().database_admin_url, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()
else:
    asyncio.run(_run_async())
