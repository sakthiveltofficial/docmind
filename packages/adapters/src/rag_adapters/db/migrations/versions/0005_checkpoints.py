"""Checkpoints (rewind a chat to an earlier message, and restore it), and the agent steps
behind each answer.

Every user message is a checkpoint. Rewinding hides that message and everything after it
(nothing is deleted); the hidden turns share a `rewind_id`, so the latest rewind can be
restored as long as the chat has not continued since.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-09
"""

from rag_adapters.db.sqlutil import run_script

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_script(
        """
        ALTER TABLE messages ADD COLUMN rewound_at timestamptz;
        ALTER TABLE messages ADD COLUMN rewind_id varchar(36);
        CREATE INDEX ix_messages_rewind ON messages (conversation_id, rewind_id)
            WHERE rewind_id IS NOT NULL;
        -- What the agents did for an answer (searches, file reads, web searches).
        ALTER TABLE messages ADD COLUMN IF NOT EXISTS agent_steps jsonb NOT NULL DEFAULT '[]'::jsonb;
        """
    )


def downgrade() -> None:
    run_script(
        """
        DROP INDEX IF EXISTS ix_messages_rewind;
        ALTER TABLE messages DROP COLUMN IF EXISTS agent_steps;
        ALTER TABLE messages DROP COLUMN IF EXISTS rewind_id;
        ALTER TABLE messages DROP COLUMN IF EXISTS rewound_at;
        """
    )
