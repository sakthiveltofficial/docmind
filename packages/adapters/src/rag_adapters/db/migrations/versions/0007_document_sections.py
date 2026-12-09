"""Documents: how many sections (heading-tree nodes) the chunker found, so the UI can say
how a file was split ("12 sections" vs "no headings: split by paragraph").

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-10
"""

from rag_adapters.db.sqlutil import run_script

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_script(
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS num_sections integer NOT NULL DEFAULT 0;"
    )


def downgrade() -> None:
    run_script("ALTER TABLE documents DROP COLUMN IF EXISTS num_sections;")
