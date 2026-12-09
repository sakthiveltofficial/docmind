import pytest
from rag_adapters.auth import AuthError, principal_from_claims
from rag_adapters.llm import ExtractiveLLM
from rag_adapters.vectorstore import _scope_filter
from rag_core.domain.models import AccessScope, Role
from rag_core.prompts import build_answer_messages, is_refusal

pytestmark = pytest.mark.unit


def test_claims_to_principal_uses_top_level_group_as_tenant():
    p = principal_from_claims(
        {
            "sub": "u1",
            "email": "bob@acme.test",
            "groups": ["/acme/finance", "/globex/ops"],
            "realm_access": {"roles": ["editor", "default-roles-chatdocs"]},
        }
    )
    assert p.tenant_id == "acme"
    assert p.groups == ("/acme/finance",)  # foreign-tenant group dropped
    assert p.roles == frozenset({Role.EDITOR})


def test_explicit_tenant_claim_wins_and_default_role_is_viewer():
    p = principal_from_claims({"sub": "u2", "tenant_id": "globex", "groups": []})
    assert p.tenant_id == "globex"
    assert p.roles == frozenset({Role.VIEWER})


def test_user_without_tenant_is_rejected():
    with pytest.raises(AuthError):
        principal_from_claims({"sub": "u3"})


def test_qdrant_filter_always_contains_tenant_and_acl():
    f = _scope_filter(AccessScope("acme", frozenset({"user:1", "group:/acme/hr"})))
    keys = [c.key for c in f.must]
    assert keys == ["tenant_id", "acl"]
    assert sorted(f.must[1].match.any) == ["group:/acme/hr", "user:1"]


async def test_extractive_llm_cites_best_sentence():
    ctx = '<source id="1" title="a">\nThe sky is blue.\n</source>\n\n<source id="2" title="b">\nRefunds are issued within 14 days of the request.\n</source>'
    msgs = build_answer_messages("How many days do refunds take?", ctx, [])
    out = "".join([d.text async for d in ExtractiveLLM().stream(msgs, 100)])
    assert "14 days" in out and "[2]" in out


async def test_extractive_llm_refuses_when_nothing_matches():
    ctx = '<source id="1" title="a">\nThe sky is blue today.\n</source>'
    msgs = build_answer_messages("What is the capital of Peru?", ctx, [])
    out = "".join([d.text async for d in ExtractiveLLM().stream(msgs, 100)])
    assert is_refusal(out)


def test_removed_signing_key_is_not_trusted_after_jwks_refresh():
    """A key the IdP drops must stop verifying once the JWK set cache expires (no per-key LRU)."""
    from rag_adapters.auth import TokenVerifier

    v = TokenVerifier(issuer="http://idp", jwks_url="http://idp/certs", audience=None)
    assert v._jwks.jwk_set_cache is not None and v._jwks.jwk_set_cache.lifespan == 300
    assert not hasattr(v._jwks, "get_signing_key") or not hasattr(
        v._jwks.get_signing_key, "cache_info"
    )
