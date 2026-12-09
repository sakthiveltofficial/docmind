"""Projects, and documents attached to a chat and/or a project.

A document belongs to the chat it was attached in, to a project, or to both (attached inside
a project chat). The same links are encoded as ACL tokens on the document and its chunks,
which is what retrieval filters on (see rag_core.services.authz.chat_scope).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-09
"""

from rag_adapters.db.sqlutil import run_script

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_script(
        """
        CREATE TABLE projects (
            id           varchar(36) PRIMARY KEY,
            tenant_id    varchar(64) NOT NULL,
            user_id      varchar(64) NOT NULL,
            name         varchar(120) NOT NULL,
            description  text NOT NULL DEFAULT '',
            created_at   timestamptz NOT NULL DEFAULT now(),
            updated_at   timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX ix_projects_user ON projects (tenant_id, user_id, updated_at DESC);

        ALTER TABLE conversations ADD COLUMN project_id varchar(36);
        CREATE INDEX ix_conversations_project ON conversations (project_id, updated_at DESC);

        ALTER TABLE documents ADD COLUMN conversation_id varchar(36);
        ALTER TABLE documents ADD COLUMN project_id varchar(36);
        CREATE INDEX ix_documents_conversation ON documents (conversation_id);
        CREATE INDEX ix_documents_project ON documents (project_id);
        CREATE INDEX ix_documents_owner ON documents (owner_id, created_at DESC);

        -- Files sent with a question, shown as chips on that message.
        ALTER TABLE messages ADD COLUMN attachments jsonb NOT NULL DEFAULT '[]'::jsonb;

        ALTER TABLE projects ENABLE ROW LEVEL SECURITY;
        ALTER TABLE projects FORCE ROW LEVEL SECURITY;
        CREATE POLICY tenant_isolation ON projects
            USING (tenant_id = current_setting('app.tenant_id', true))
            WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'app_user') THEN
                GRANT SELECT, INSERT, UPDATE, DELETE ON projects TO app_user;
            END IF;
        END $$;
        """
    )


def downgrade() -> None:
    run_script(
        """
        DROP TABLE IF EXISTS projects;
        ALTER TABLE conversations DROP COLUMN IF EXISTS project_id;
        ALTER TABLE documents DROP COLUMN IF EXISTS conversation_id;
        ALTER TABLE documents DROP COLUMN IF EXISTS project_id;
        ALTER TABLE messages DROP COLUMN IF EXISTS attachments;
        """
    )
