"""The data that crosses service boundaries. Every agent speaks these two shapes, whatever
the transport (in process, A2A over HTTP, or a Temporal activity):

    AgentTask   supervisor -> agent   what to find, for whom, with which budget
    AgentReport agent -> supervisor   the passages that support it, plus what it did

Agents are stateless: a report carries the passages themselves, not ids into some shared
notebook, so any replica of any agent can serve any task.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field
from rag_core.domain.models import RetrievedChunk


class Budget(BaseModel):
    max_steps: int = 6
    max_tool_calls: int = 8
    step_max_tokens: int = 800


class AgentTask(BaseModel):
    task: str  # the self-contained sub-task the supervisor wrote
    model: str = ""  # LLM alias for this turn (the user's choice); empty = the default
    question: str  # the user's original request, for context
    workspace: str = ""  # rendered facts about the chat/project and its files
    scope_token: str  # signed access scope; opaque to the agent, checked by the tools
    reranked: bool = True  # search scores are reranker scores (0-1), comparable to the bar
    min_relevance: float = 0.3
    budget: Budget = Field(default_factory=Budget)


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class AgentReport(BaseModel):
    agent: str
    evidence: list[RetrievedChunk] = Field(default_factory=list)
    steps: list[dict[str, Any]] = Field(default_factory=list)  # tool trail shown to the user
    note: str = ""  # the agent's own words when it found nothing, or ran out of budget
    usage: Usage = Field(default_factory=Usage)


class AgentInfo(BaseModel):
    """What the supervisor needs to know about an agent it may delegate to."""

    name: str  # short id, becomes the tool ask_<name>_agent
    description: str  # when to use it (shown to the supervisor model)
    url: str = ""  # A2A endpoint; empty for in-process agents


class SupervisorBudget(BaseModel):
    max_steps: int = 4
    max_delegations: int = 3
    step_max_tokens: int = 800


class SupervisorRequest(BaseModel):
    """One turn for the supervisor: the input of the Temporal workflow."""

    question: str
    model: str = ""  # LLM alias the user picked for this turn; agents use it too
    history: list[dict[str, str]] = Field(default_factory=list)
    summary: str = ""
    workspace: str = ""
    scope_token: str
    reranked: bool = True
    min_relevance: float = 0.3
    budget: SupervisorBudget = Field(default_factory=SupervisorBudget)
    agent_budget: Budget = Field(default_factory=Budget)
    research_max_tool_calls: int = 4
    has_files: bool = True  # False: nothing to search in this chat/project


class SupervisorResult(BaseModel):
    evidence: list[RetrievedChunk] = Field(default_factory=list)
    steps: list[dict[str, Any]] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    delegations: int = 0
    candidates: int = 0  # passages seen across all agents
    # "documents": answer from the evidence, with citations. "general": the request does not
    # need the user's files or the web (chit-chat, general knowledge, writing help, memory).
    mode: str = "documents"
