import pytest
from rag_core.services.cache_keys import answer_key, chunk_embedding_key, normalize_query
from rag_core.services.ids import chunk_point_id, collection_name, original_key

pytestmark = pytest.mark.unit


def test_point_ids_are_deterministic_and_versioned():
    assert chunk_point_id("d1", 1, 0) == chunk_point_id("d1", 1, 0)
    assert chunk_point_id("d1", 1, 0) != chunk_point_id("d1", 2, 0)
    assert chunk_point_id("d1", 1, 0) != chunk_point_id("d1", 1, 1)


def test_collection_is_per_embedding_model():
    assert collection_name("BAAI/bge-small-en-v1.5", 384) == "chunks__baai_bge_small_en_v1_5__384"
    assert collection_name("text-embedding-3-small", 1536) != collection_name(
        "BAAI/bge-small-en-v1.5", 384
    )


def test_original_key_is_sanitised():
    key = original_key("acme", "d1", "../../etc/passwd weird name.pdf")
    assert key.startswith("acme/d1/original/")
    assert "/" not in key.removeprefix("acme/d1/original/")


def test_normalize_query():
    assert normalize_query("  What is   the Refund policy?? ") == "what is the refund policy"


def _key(**over):
    base = dict(
        tenant_id="acme",
        index_version=3,
        acl_fp="fp1",
        llm_model="claude",
        prompt_version="answer-v1",
        query="What is the refund policy?",
    )
    base.update(over)
    return answer_key(**base)


def test_answer_key_isolates_tenant_acl_version_model_and_prompt():
    k = _key()
    assert k == _key(query="what is the refund policy")  # normalisation
    for change in (
        {"tenant_id": "globex"},
        {"acl_fp": "fp2"},
        {"index_version": 4},
        {"llm_model": "openai"},
        {"prompt_version": "answer-v2"},
    ):
        assert _key(**change) != k, change


def test_chunk_embedding_key_is_model_specific():
    assert chunk_embedding_key("m1", "hello") != chunk_embedding_key("m2", "hello")
