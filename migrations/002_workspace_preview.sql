-- Isolated session-based read access. No exchange credentials or orders.
BEGIN;
CREATE ROLE scrooge_preview NOLOGIN NOBYPASSRLS;
CREATE ROLE scrooge_session_issuer NOLOGIN NOBYPASSRLS;
GRANT USAGE ON SCHEMA tenancy TO scrooge_preview, scrooge_session_issuer;

CREATE TABLE tenancy.preview_sessions (
    token_digest text PRIMARY KEY CHECK (token_digest ~ '^[0-9a-f]{64}$'),
    owner_id text NOT NULL REFERENCES tenancy.workspaces(owner_id),
    expires_at timestamptz NOT NULL DEFAULT (now() + interval '15 minutes')
);
CREATE INDEX preview_session_expiry ON tenancy.preview_sessions(expires_at);
ALTER TABLE tenancy.preview_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenancy.preview_sessions FORCE ROW LEVEL SECURITY;
GRANT INSERT (token_digest, owner_id) ON tenancy.preview_sessions TO scrooge_session_issuer;
GRANT SELECT, DELETE ON tenancy.preview_sessions TO scrooge_preview;
CREATE POLICY issue_session ON tenancy.preview_sessions FOR INSERT TO scrooge_session_issuer
    WITH CHECK (true);
CREATE POLICY current_session ON tenancy.preview_sessions FOR SELECT TO scrooge_preview
    USING (token_digest = current_setting('scrooge.session_digest', true)
           AND expires_at > statement_timestamp());
CREATE POLICY end_session ON tenancy.preview_sessions FOR DELETE TO scrooge_preview
    USING (token_digest = current_setting('scrooge.session_digest', true));

-- Resolve the owner from the session on every statement, including stream refreshes.
GRANT SELECT ON tenancy.workspaces, tenancy.exchange_accounts TO scrooge_preview;
CREATE POLICY preview_workspace ON tenancy.workspaces FOR SELECT TO scrooge_preview
    USING (active AND owner_id IN (SELECT owner_id FROM tenancy.preview_sessions));
CREATE POLICY preview_accounts ON tenancy.exchange_accounts FOR SELECT TO scrooge_preview
    USING (active AND workspace_id IN (SELECT workspace_id FROM tenancy.workspaces));

COMMIT;
