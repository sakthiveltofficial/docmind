"""Initial schema with Row-Level Security.

Revision ID: 0001
Revises:
Create Date: 2026-12-09
"""

from rag_adapters.db.sqlutil import run_script

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TENANT_TABLES = ["users", "documents", "conversations", "messages", "audit_log", "usage_daily"]


def upgrade() -> None:
    run_script(
        """
        CREATE TABLE tenants (
            id            varchar(64) PRIMARY KEY,
            index_version integer NOT NULL DEFAULT 1,
            created_at    timestamptz NOT NULL DEFAULT now()
        );

        CREATE TABLE users (
            id           varchar(64) PRIMARY KEY,
            tenant_id    varchar(64) NOT NULL REFERENCES tenants(id),
            email        varchar(320) NOT NULL DEFAULT '',
            name         varchar(200) NOT NULL DEFAULT '',
            roles        text[] NOT NULL DEFAULT '{}',
            groups       text[] NOT NULL DEFAULT '{}',
            last_seen_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX ix_users_tenant ON users (tenant_id);

        CREATE TABLE documents (
            id              varchar(36) PRIMARY KEY,
            tenant_id       varchar(64) NOT NULL REFERENCES tenants(id),
            owner_id        varchar(64) NOT NULL,
            filename        varchar(255) NOT NULL,
            content_type    varchar(160) NOT NULL,
            size_bytes      bigint NOT NULL DEFAULT 0,
            blob_key        text NOT NULL,
            sha256          varchar(64),
            status          varchar(32) NOT NULL,
            error           text,
            visibility      varchar(16) NOT NULL,
            grants          text[] NOT NULL DEFAULT '{}',
            acl             text[] NOT NULL CHECK (cardinality(acl) > 0),
            version         integer NOT NULL DEFAULT 1,
            embedding_model varchar(200),
            collection      varchar(200),
            num_pages       integer NOT NULL DEFAULT 0,
            num_chunks      integer NOT NULL DEFAULT 0,
            duplicate_of    varchar(36),
            created_at      timestamptz NOT NULL DEFAULT now(),
            updated_at      timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX ix_documents_tenant_created ON documents (tenant_id, created_at DESC);
        CREATE INDEX ix_documents_acl ON documents USING gin (acl);
        CREATE INDEX ix_documents_dedup ON documents (tenant_id, owner_id, sha256);

        CREATE TABLE outbox (
            id           bigserial PRIMARY KEY,
            topic        varchar(100) NOT NULL,
            key          varchar(100) NOT NULL,
            payload      jsonb NOT NULL,
            headers      jsonb NOT NULL DEFAULT '{}',
            attempts     integer NOT NULL DEFAULT 0,
            created_at   timestamptz NOT NULL DEFAULT now(),
            published_at timestamptz
        );
        CREATE INDEX ix_outbox_pending ON outbox (id) WHERE published_at IS NULL;

        CREATE TABLE conversations (
            id         varchar(36) PRIMARY KEY,
            tenant_id  varchar(64) NOT NULL REFERENCES tenants(id),
            user_id    varchar(64) NOT NULL,
            title      varchar(200) NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX ix_conversations_user ON conversations (tenant_id, user_id, updated_at DESC);

        CREATE TABLE messages (
            id               varchar(36) PRIMARY KEY,
            conversation_id  varchar(36) NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            tenant_id        varchar(64) NOT NULL,
            user_id          varchar(64) NOT NULL,
            role             varchar(16) NOT NULL,
            content          text NOT NULL,
            citations        jsonb NOT NULL DEFAULT '[]',
            trace_id         varchar(64),
            cached           boolean NOT NULL DEFAULT false,
            grounded         boolean NOT NULL DEFAULT true,
            latency_ms       integer,
            feedback         smallint,
            feedback_comment text,
            created_at       timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX ix_messages_conversation ON messages (conversation_id, created_at);

        -- Append-only: the app role gets INSERT/SELECT but no UPDATE/DELETE (see grants).
        CREATE TABLE audit_log (
            id         bigserial PRIMARY KEY,
            tenant_id  varchar(64) NOT NULL,
            user_id    varchar(64) NOT NULL,
            action     varchar(64) NOT NULL,
            query_hash varchar(64),
            doc_ids    text[] NOT NULL DEFAULT '{}',
            message_id varchar(36),
            meta       jsonb NOT NULL DEFAULT '{}',
            created_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX ix_audit_tenant ON audit_log (tenant_id, id DESC);

        CREATE TABLE usage_daily (
            tenant_id     varchar(64) NOT NULL,
            day           date NOT NULL,
            requests      integer NOT NULL DEFAULT 0,
            cache_hits    integer NOT NULL DEFAULT 0,
            input_tokens  bigint NOT NULL DEFAULT 0,
            output_tokens bigint NOT NULL DEFAULT 0,
            PRIMARY KEY (tenant_id, day)
        );
        """
    )

    # ---------------------------------------------------------------- Row-Level Security
    # current_setting(..., true) returns NULL when unset -> the comparison is never true ->
    # no rows visible. FORCE makes the policy apply even to the table owner.
    run_script(
        """
        ALTER TABLE tenants ENABLE ROW LEVEL SECURITY;
        ALTER TABLE tenants FORCE ROW LEVEL SECURITY;
        CREATE POLICY tenant_isolation ON tenants
            USING (id = current_setting('app.tenant_id', true))
            WITH CHECK (id = current_setting('app.tenant_id', true));
        """
    )
    for table in TENANT_TABLES:
        run_script(
            f"""
            ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;
            ALTER TABLE {table} FORCE ROW LEVEL SECURITY;
            CREATE POLICY tenant_isolation ON {table}
                USING (tenant_id = current_setting('app.tenant_id', true))
                WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
            """
        )

    # ---------------------------------------------------------------- app role grants
    run_script(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'app_user') THEN
                GRANT USAGE ON SCHEMA public TO app_user;
                GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO app_user;
                GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO app_user;
                REVOKE UPDATE, DELETE ON audit_log FROM app_user;
            END IF;
        END $$;
        """
    )


def downgrade() -> None:
    run_script(
        """
        DROP TABLE IF EXISTS usage_daily, audit_log, messages, conversations, outbox,
            documents, users, tenants CASCADE;
        """
    )
