# ADR 0005: Distributed agents with Temporal, A2A and MCP

**Status:** accepted

## Context

Answers are gathered by a supervisor that delegates to specialist agents (RAG, web research), each a ReAct loop over tool calls. Running all of it inside query-api ties agent capacity to API capacity. A crash mid-turn loses the turn, and adding an agent or a tool means changing query-api.

## Decision

- **Temporal runs the supervisor.** Each turn is a `SupervisorTurn` workflow. The supervisor loop is deterministic code. Its only side effects are two activities: `plan_step` (one LLM call) and `delegate` (one agent call). Both are recorded, retried and heart-beating, so a dead worker is replaced within 15 s and finished calls are never repeated.
- **Agents are A2A services.** Each publishes an agent card and accepts JSON-RPC `message/send` or `message/stream` with a typed `AgentTask`. With streaming, each step arrives as a status-update event, and the delegate activity signals it to the workflow so the UI shows it live. The final `AgentReport` carries the chosen passages themselves. Agents are stateless.
- **Tools come from MCP servers.** Agents discover tools with `list_tools` and call them with `call_tool`. The docs server holds the retrieval stack. The web server holds the only copy of the Tavily key.
- **Signed scope tokens.** query-api signs the user's scope (tenant, ACL principals, files in the chat) as a short-lived HMAC token. Agents forward it in MCP `_meta`. The docs server verifies it and searches only inside it. Agents never hold the key.
- **One implementation, two runtimes.** `agentkit.supervisor.run_supervisor` takes `plan` and `delegate` functions. In process they call the LLM and the agents directly, with in-memory MCP servers. In Temporal they are activities.

## Consequences

- Agents, tool servers and supervisor workers scale independently, and any replica serves any request.
- A turn survives a worker crash. Every turn is inspectable in the Temporal UI.
- Third-party A2A agents and MCP servers can be added by configuration.
- A prompt-injected agent cannot read outside the user's scope.
- Cost: a Temporal cluster to operate, and one more network hop per tool call (small next to LLM latency).
