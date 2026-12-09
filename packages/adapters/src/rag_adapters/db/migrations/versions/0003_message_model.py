"""Record which LLM produced each assistant message (audit, and shown in the chat history).

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-09
"""

from rag_adapters.db.sqlutil import run_script

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_script("ALTER TABLE messages ADD COLUMN model varchar(128);")


def downgrade() -> None:
    run_script("ALTER TABLE messages DROP COLUMN model;")
