from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from rag_core.config import Settings

from query_api import agents
from query_api.graph import nodes
from query_api.graph.state import ChatState


def build_graph(checkpointer: Any | None = None) -> Any:
    """One chat turn:

    guard_input -> cache_lookup -> supervisor -> authorize -> generate -> guard_output
                                    (delegates to the RAG / research agents)
    (blocked -> respond_refusal; cache hit -> respond_cached; no evidence -> respond_refusal;
     a request that needs no files or web -> generate_general, a direct answer)
    """
    g = StateGraph(ChatState)
    for name in (
        "guard_input",
        "cache_lookup",
        "authorize",
        "generate",
        "guard_output",
        "respond_refusal",
        "respond_cached",
        "generate_general",
    ):
        g.add_node(name, getattr(nodes, name))
    g.add_node("supervisor", agents.supervisor)  # type: ignore[call-overload]

    g.add_edge(START, "guard_input")
    g.add_conditional_edges("guard_input", nodes.after_guard, ["respond_refusal", "cache_lookup"])
    g.add_conditional_edges("cache_lookup", nodes.after_cache, ["respond_cached", "supervisor"])
    g.add_conditional_edges(
        "supervisor", agents.after_supervisor, ["authorize", "generate_general"]
    )
    g.add_conditional_edges("authorize", agents.after_authorize, ["generate", "respond_refusal"])
    g.add_edge("generate", "guard_output")
    g.add_edge("guard_output", END)
    g.add_edge("respond_refusal", END)
    g.add_edge("respond_cached", END)
    g.add_edge("generate_general", END)
    return g.compile(checkpointer=checkpointer)


async def build_checkpointer(s: Settings) -> Any | None:
    """LangGraph checkpoints: the graph state after every node of every turn, stored under
    thread_id = the turn's message id. They make a turn inspectable step by step (what the
    supervisor saw, which evidence survived `authorize`) and replayable from any node.

    "postgres" keeps them in Postgres (deployments); "memory" in process (tests, local dev on
    Windows, where psycopg's async driver cannot use the default event loop)."""
    if s.graph_checkpointer == "none":
        return None
    if s.graph_checkpointer == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    # psycopg wants a plain URL; the checkpoint tables are created by the table owner.
    url = s.database_admin_url.replace("postgresql+asyncpg://", "postgresql://")
    pool = AsyncConnectionPool(
        url,
        max_size=s.db_pool_size,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=False,
    )
    await pool.open()
    saver = AsyncPostgresSaver(pool)  # type: ignore[arg-type]
    await saver.setup()
    return saver


async def build_graph_with_checkpoints(s: Settings) -> Any:
    return build_graph(await build_checkpointer(s))
