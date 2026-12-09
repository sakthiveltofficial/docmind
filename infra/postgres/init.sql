-- Runs once when the Postgres volume is created.
-- The application connects as app_user: NOT a superuser and NOT the table owner,
-- so Row-Level Security policies are always enforced for it.
CREATE ROLE app_user WITH LOGIN PASSWORD 'app_password' NOSUPERUSER NOCREATEDB NOCREATEROLE;
GRANT CONNECT ON DATABASE ragdb TO app_user;

-- Separate database for Langfuse (optional observability profile).
CREATE DATABASE langfuse;
