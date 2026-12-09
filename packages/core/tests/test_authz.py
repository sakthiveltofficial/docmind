import pytest
from rag_core.services.authz import (
    acl_fingerprint,
    attachment_acl,
    can_read,
    chat_scope,
)


def test_chat_attachment_is_visible_only_in_that_chat() -> None:
    acl = attachment_acl(owner_id="u1", conversation_id="c1")
    assert acl == ["chat:c1", "owner:u1"]
    assert can_read(chat_scope("t", "c1", None).principals, acl)
    assert not can_read(chat_scope("t", "c2", None).principals, acl)


def test_project_files_are_shared_by_every_chat_in_the_project() -> None:
    acl = attachment_acl(owner_id="u1", project_id="p1")
    assert can_read(chat_scope("t", "c1", "p1").principals, acl)
    assert can_read(chat_scope("t", "c9", "p1").principals, acl)
    assert not can_read(chat_scope("t", "c1", "p2").principals, acl)
    assert not can_read(chat_scope("t", "c1", None).principals, acl)


def test_file_dropped_in_a_project_chat_belongs_to_chat_and_project() -> None:
    acl = attachment_acl(owner_id="u1", conversation_id="c1", project_id="p1")
    assert acl == ["chat:c1", "owner:u1", "project:p1"]
    # Another chat in the same project sees it...
    assert can_read(chat_scope("t", "c2", "p1").principals, acl)
    # ...a chat outside the project does not.
    assert not can_read(chat_scope("t", "c3", None).principals, acl)


def test_owner_token_never_grants_retrieval() -> None:
    acl = attachment_acl(owner_id="u1", conversation_id="c1")
    for scope in (chat_scope("t", "c2", None), chat_scope("t", "c2", "p1")):
        assert "owner:u1" not in scope.principals
        assert not can_read(scope.principals, acl)


def test_document_must_be_placed_somewhere() -> None:
    with pytest.raises(ValueError):
        attachment_acl(owner_id="u1")


def test_scope_is_exactly_one_token_and_fingerprints_differ() -> None:
    a, b = chat_scope("t", "c1", None), chat_scope("t", "c2", None)
    assert len(a.principals) == 1
    assert acl_fingerprint(a.principals) != acl_fingerprint(b.principals)
    assert acl_fingerprint(chat_scope("t", "c1", "p").principals) == acl_fingerprint(
        chat_scope("t", "c2", "p").principals
    )  # chats in one project may share cached answers: they read the same files
