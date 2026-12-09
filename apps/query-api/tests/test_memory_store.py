"""The Mem0-backed memory store keeps DocMind's memory rules: per-user namespaces, no
deleting another user's memory, personal data masked before Mem0 sees it."""

from __future__ import annotations

import pytest
from query_api.memory_store import DuplicateOrUnsafe, Mem0MemoryStore
from rag_core.config import Settings
from rag_core.domain.models import Principal
from rag_core.services.guardrails import RegexPiiMasker

pytestmark = pytest.mark.unit


class FakeMem0:
    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}
        self.added: list[tuple[list, dict]] = []

    async def add(self, messages, *, user_id, metadata=None, infer=True):
        self.added.append((messages, {"user_id": user_id, "infer": infer}))
        mid = f"m{len(self.rows) + 1}"
        self.rows[mid] = {
            "id": mid,
            "memory": messages[0]["content"],
            "user_id": user_id,
            "metadata": metadata,
        }
        return {"results": [{"id": mid, "event": "ADD"}]}

    async def get_all(self, *, filters, top_k=20):
        return {
            "results": [r for r in self.rows.values() if r["user_id"] == filters["user_id"]][:top_k]
        }

    async def get(self, memory_id):
        return self.rows.get(memory_id)

    async def delete(self, memory_id):
        self.rows.pop(memory_id)

    async def delete_all(self, *, user_id):
        self.rows = {k: v for k, v in self.rows.items() if v["user_id"] != user_id}


def user(uid: str) -> Principal:
    return Principal(user_id=uid, tenant_id="acme")


async def test_mem0_store_namespaces_users_and_masks_personal_data():
    fake = FakeMem0()
    store = Mem0MemoryStore(Settings(), RegexPiiMasker(), dim=384, memory=fake)
    alice, bob = user("alice"), user("bob")

    await store.add(alice, "Prefers bullet points")
    assert [m["content"] for m in await store.list(alice, 10)] == ["Prefers bullet points"]
    assert await store.list(bob, 10) == []
    with pytest.raises(DuplicateOrUnsafe):
        await store.add(alice, "Prefers bullet points")

    mid = (await store.list(alice, 10))[0]["id"]
    assert await store.delete(bob, mid) is False  # never another user's memory
    assert await store.delete(alice, mid) is True

    await store.learn(alice, "I work in finance, mail me at alice@example.com", "conv-1", llm=None)  # type: ignore[arg-type]
    sent = fake.added[-1][0][0]["content"]
    assert "alice@example.com" not in sent and fake.added[-1][1]["user_id"] == "acme:alice"
    assert await store.clear(alice) == 1 and await store.list(alice, 10) == []
