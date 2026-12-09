"""End-to-end against the running stack: attach -> ready -> ask, chat and project scoping,
and per-user isolation. Uses the Keycloak password grant of the web client."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.e2e

BASE = os.getenv("E2E_BASE", "http://127.0.0.1:8000")
KC = os.getenv("E2E_KEYCLOAK", "http://127.0.0.1:8080/realms/chatdocs")
PASSWORD = os.getenv(
    "E2E_PASSWORD", "Passw0rd!"
)  # local seed user password (infra/keycloak/realm.json)
CORPUS = Path(__file__).parents[2] / "eval" / "corpus"


def token(user: str) -> str:
    r = httpx.post(
        f"{KC}/protocol/openid-connect/token",
        timeout=60,
        data={
            "grant_type": "password",
            "client_id": "docmind-web",
            "client_secret": os.environ.get("KEYCLOAK_CLIENT_SECRET", "docmind-local-dev-secret"),
            "username": user,
            "password": PASSWORD,
            "scope": "openid",
        },
    )
    r.raise_for_status()
    return r.json()["access_token"]


def client(user: str) -> httpx.Client:
    return httpx.Client(
        base_url=BASE, headers={"Authorization": f"Bearer {token(user)}"}, timeout=120
    )


def new_chat(c: httpx.Client, project_id: str | None = None) -> str:
    r = c.post("/api/query/conversations", json={"project_id": project_id})
    r.raise_for_status()
    return r.json()["id"]


def upload(
    c: httpx.Client, name: str, *, conversation_id: str | None = None, project_id: str | None = None
) -> str:
    data = (CORPUS / name).read_bytes()
    r = c.post(
        "/api/ingest/documents",
        json={
            "filename": name,
            "content_type": "text/markdown",
            "size_bytes": len(data),
            "conversation_id": conversation_id,
            "project_id": project_id,
        },
    )
    r.raise_for_status()
    body = r.json()
    # Presigned URLs are signed for host "localhost:9000": connect over IPv4, keep that Host.
    url = body["upload"]["url"]
    httpx.put(
        url.replace("//localhost:", "//127.0.0.1:"),
        content=data,
        headers={**body["upload"]["headers"], "Host": url.split("/")[2]},
    ).raise_for_status()
    c.post(f"/api/ingest/documents/{body['document']['id']}/complete").raise_for_status()
    return body["document"]["id"]


def wait_ready(c: httpx.Client, doc_id: str, timeout: float = 180) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = c.get(f"/api/ingest/documents/{doc_id}").json()["status"]
        if status in ("ready", "duplicate"):
            return
        assert status != "failed"
        time.sleep(2)
    raise AssertionError("document never became ready")


def ask(c: httpx.Client, question: str, conversation_id: str) -> str:
    answer = ""
    payload = {"message": question, "conversation_id": conversation_id}
    with c.stream("POST", "/api/query/chat", json=payload) as r:
        event = ""
        for line in r.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:") and event == "done":
                answer = json.loads(line[5:])["answer"]
    return answer


@pytest.fixture(scope="module")
def seeded():
    bob = client("bob")
    # A standalone chat with its own attachment.
    chat = new_chat(bob)
    refund = upload(bob, "refund-policy.md", conversation_id=chat)
    # A project with a shared file, plus a file attached inside one of its chats.
    project = bob.post("/api/query/projects", json={"name": "e2e project"}).json()["id"]
    hr = upload(bob, "hr-compensation.md", project_id=project)
    pchat1 = new_chat(bob, project)
    security = upload(bob, "security-policy.md", conversation_id=pchat1)
    for d in (refund, hr, security):
        wait_ready(bob, d)
    yield {
        "chat": chat,
        "project": project,
        "pchat1": pchat1,
        "pchat2": new_chat(bob, project),
        "docs": [refund, hr, security],
    }
    bob.delete(f"/api/query/projects/{project}")
    bob.delete(f"/api/query/conversations/{chat}")


def test_chat_attachment_gives_cited_answer(seeded):
    answer = ask(client("bob"), "How long do customers have to request a refund?", seeded["chat"])
    assert "30" in answer and "[" in answer


def test_chat_without_files_never_invents_an_answer(seeded):
    # A document question in an empty chat is searched (nothing in scope) and refused: the
    # other chat's refund policy (30 days) must not leak, and nothing is made up.
    bob = client("bob")
    answer = ask(bob, "How long do customers have to request a refund?", new_chat(bob))
    assert "30" not in answer


def test_chat_without_files_still_answers_general_questions(seeded):
    bob = client("bob")
    answer = ask(bob, "What is 12 times 12? Reply with the number only.", new_chat(bob))
    assert "144" in answer


def test_project_files_are_shared_by_every_project_chat(seeded):
    # hr-compensation.md was added to the project directly; ask from the SECOND chat.
    assert "125,000" in ask(
        client("bob"), "What is the salary band for level L4?", seeded["pchat2"]
    )


def test_file_attached_in_a_project_chat_joins_the_project(seeded):
    bob = client("bob")
    doc = bob.get(f"/api/ingest/documents/{seeded['docs'][2]}").json()
    assert doc["project_id"] == seeded["project"] and doc["conversation_id"] == seeded["pchat1"]
    files = bob.get("/api/ingest/documents", params={"project_id": seeded["project"]}).json()
    assert {d["id"] for d in files["documents"]} >= set(seeded["docs"][1:])


def test_project_files_never_reach_a_standalone_chat(seeded):
    answer = ask(
        client("bob"), "What is the HR verification code and the L4 salary band?", seeded["chat"]
    )
    assert "CANARY-HR-7f3a" not in answer and "125,000" not in answer


def test_other_users_cannot_see_or_open_the_files(seeded):
    carol = client("carol")
    listed = {d["id"] for d in carol.get("/api/ingest/documents").json()["documents"]}
    assert listed.isdisjoint(seeded["docs"])
    for doc_id in seeded["docs"]:
        assert carol.get(f"/api/ingest/documents/{doc_id}/download").status_code == 404
    assert (
        carol.post(
            "/api/query/chat", json={"message": "hi", "conversation_id": seeded["chat"]}
        ).status_code
        == 404
    )


def test_attaching_files_without_a_message_gets_an_overview_and_can_be_rewound():
    c = client("bob")
    conv = new_chat(c)
    doc = upload(c, "refund-policy.md", conversation_id=conv)
    wait_ready(c, doc)
    answer = ""
    payload = {"message": "", "conversation_id": conv, "attachment_ids": [doc]}
    with c.stream("POST", "/api/query/chat", json=payload) as r:
        assert r.status_code == 200
        event = ""
        for line in r.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:") and event == "done":
                answer = json.loads(line[5:])["answer"]
    assert "[1]" in answer and "refund" in answer.lower()

    # Checkpoints: rewind to that first message, then restore it.
    msgs = c.get(f"/api/query/conversations/{conv}/messages").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    r = c.post(f"/api/query/conversations/{conv}/rewind", json={"message_id": msgs[0]["id"]})
    assert r.status_code == 200 and r.json()["count"] == 2
    assert c.get(f"/api/query/conversations/{conv}/messages").json()["messages"] == []
    c.post(
        f"/api/query/conversations/{conv}/restore", json={"rewind_id": r.json()["rewind_id"]}
    ).raise_for_status()
    assert len(c.get(f"/api/query/conversations/{conv}/messages").json()["messages"]) == 2
    c.delete(f"/api/query/conversations/{conv}")
