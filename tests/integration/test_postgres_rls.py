"""Real Postgres: Row-Level Security isolates tenants even if a query forgets its WHERE."""

import pytest

pytestmark = pytest.mark.integration

testcontainers = pytest.importorskip("testcontainers.postgres")


@pytest.fixture(scope="module")
def pg_urls():
    with testcontainers.PostgresContainer(
        "postgres:16-alpine", username="postgres", password="postgres", dbname="ragdb"
    ) as pg:
        host, port = pg.get_container_host_ip(), pg.get_exposed_port(5432)

        admin = f"postgresql+asyncpg://postgres:postgres@{host}:{port}/ragdb"
        app = f"postgresql+asyncpg://app_user:app_password@{host}:{port}/ragdb"
        yield admin, app


async def test_rls_blocks_cross_tenant_reads(pg_urls, monkeypatch):
    import sqlalchemy as sa
    from alembic import command
    from sqlalchemy.ext.asyncio import create_async_engine

    admin_url, app_url = pg_urls
    eng = create_async_engine(admin_url)
    async with eng.begin() as c:
        await c.execute(sa.text("CREATE ROLE app_user LOGIN PASSWORD 'app_password'"))
    await eng.dispose()

    monkeypatch.setenv("DATABASE_ADMIN_URL", admin_url)
    from rag_core.config import get_settings

    get_settings.cache_clear()

    import asyncio

    from rag_adapters.db.migrate import alembic_config

    await asyncio.to_thread(command.upgrade, alembic_config(), "head")

    from rag_adapters.db import Database, repo
    from rag_core.domain.models import Principal, Role

    db = Database(app_url, 2)
    acme = Principal(
        user_id="u1", tenant_id="acme", email="", name="", groups=(), roles=frozenset({Role.EDITOR})
    )
    async with db.tenant_session("acme") as s:
        await repo.ensure_tenant(s, "acme")
        await repo.create_conversation(s, acme, "acme secret chat")
    async with db.tenant_session("globex") as s:
        rows = (
            await s.execute(sa.text("SELECT title FROM conversations"))
        ).all()  # no WHERE on purpose
    assert rows == []
    async with db.tenant_session("acme") as s:
        rows = (await s.execute(sa.text("SELECT title FROM conversations"))).all()
    assert rows == [("acme secret chat",)]
    await db.dispose()


async def test_two_copies_parsed_at_once_index_only_one(pg_urls):
    """The parser's check-and-claim runs under an advisory lock: when the same file is
    uploaded twice in a row and both copies are parsed at the same moment, exactly one is
    indexed and the other becomes its duplicate. (Uses the schema the RLS test migrated.)"""
    import asyncio
    import uuid

    from rag_adapters.db import Database, repo
    from rag_core.services.authz import attachment_acl

    _, app_url = pg_urls
    db = Database(app_url, 4)
    acl = attachment_acl(owner_id="u1", project_id="p1")
    ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    async with db.tenant_session("acme") as s:
        for doc_id in ids:
            await repo.create_document(
                s,
                id=doc_id,
                tenant_id="acme",
                owner_id="u1",
                filename="invoice.pdf",
                content_type="application/pdf",
                size_bytes=10,
                blob_key=f"k/{doc_id}",
                status="parsing",
                visibility="private",
                grants=[],
                conversation_id=None,
                project_id="p1",
                acl=acl,
            )

    async def check_and_claim(doc_id: str) -> str | None:
        async with db.tenant_session("acme") as s:
            place = {"conversation_id": None, "project_id": "p1"}
            await repo.lock_content(s, sha256="ab" * 32, owner_id="u1", **place)
            original = await repo.find_duplicate(
                s, sha256="ab" * 32, owner_id="u1", exclude_id=doc_id, **place
            )
            await asyncio.sleep(0.2)  # widen the window a racing copy would slip through
            if original is None:
                await repo.claim_content(s, doc_id, "ab" * 32)
            return original.id if original else None

    results = await asyncio.gather(*(check_and_claim(d) for d in ids))
    await db.dispose()
    assert sorted(r is None for r in results) == [False, True]  # one original, one duplicate
    assert set(results) - {None} <= set(ids)
