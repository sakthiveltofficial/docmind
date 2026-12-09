"""Answer mode: whether an answer came from the user's documents (cited) or is a direct,
general answer (chit-chat, general knowledge, writing help) that used no files.

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-10
"""

from rag_adapters.db.sqlutil import run_script

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_script(
        "ALTER TABLE messages ADD COLUMN IF NOT EXISTS mode varchar(16) NOT NULL DEFAULT 'documents';"
    )


def downgrade() -> None:
    run_script("ALTER TABLE messages DROP COLUMN IF EXISTS mode;")
