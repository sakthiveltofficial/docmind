"""Short-/long-term memory: pinned + compacted conversations, user settings, memories.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-09
"""

from rag_adapters.db.sqlutil import run_script

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_script(
        """
        ALTER TABLE conversations ADD COLUMN pinned boolean NOT NULL DEFAULT false;
        ALTER TABLE conversations ADD COLUMN summary text NOT NULL DEFAULT '';
        ALTER TABLE conversations ADD COLUMN compacted_count integer NOT NULL DEFAULT 0;
        ALTER TABLE conversations ADD COLUMN compactions integer NOT NULL DEFAULT 0;

        CREATE TABLE user_settings (
            tenant_id            varchar(64) NOT NULL,
            user_id              varchar(64) NOT NULL,
            instructions         text NOT NULL DEFAULT '',
            memory_enabled       boolean NOT NULL DEFAULT true,
            auto_compact_tokens  integer,
            updated_at           timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (tenant_id, user_id)
        );

        CREATE TABLE memories (
            id               varchar(36) PRIMARY KEY,
            tenant_id        varchar(64) NOT NULL,
            user_id          varchar(64) NOT NULL,
            content          text NOT NULL,
            source           varchar(16) NOT NULL DEFAULT 'manual',
            conversation_id  varchar(36),
            created_at       timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX ix_memories_user ON memories (tenant_id, user_id, created_at DESC);
        """
    )
    for table in ("user_settings", "memories"):
        run_script(
            f"""
            ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;
            ALTER TABLE {table} FORCE ROW LEVEL SECURITY;
            CREATE POLICY tenant_isolation ON {table}
                USING (tenant_id = current_setting('app.tenant_id', true))
                WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
            """
        )
    run_script(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'app_user') THEN
                GRANT SELECT, INSERT, UPDATE, DELETE ON user_settings, memories TO app_user;
            END IF;
        END $$;
        """
    )


def downgrade() -> None:
    run_script(
        """
        DROP TABLE IF EXISTS memories, user_settings;
        ALTER TABLE conversations DROP COLUMN IF EXISTS pinned;
        ALTER TABLE conversations DROP COLUMN IF EXISTS summary;
        ALTER TABLE conversations DROP COLUMN IF EXISTS compacted_count;
        ALTER TABLE conversations DROP COLUMN IF EXISTS compactions;
        """
    )
