"""The agent layer of a chat turn, as seen from query-api.

The supervisor node signs the user's access scope, hands the turn to an agent runtime and
returns the evidence it gathered. The runtime is either in process (tests, single node) or
Temporal (durable, distributed; see apps/agents). The agents themselves live in agentkit.
"""

from query_api.agents.node import after_authorize, after_supervisor, supervisor

__all__ = ["after_authorize", "after_supervisor", "supervisor"]
