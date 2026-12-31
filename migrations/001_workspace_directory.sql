-- Apply once in a dedicated database as a migration owner, never as the API.
BEGIN;
CREATE ROLE scrooge_directory NOLOGIN NOBYPASSRLS;
CREATE ROLE scrooge_provision NOLOGIN NOBYPASSRLS;
CREATE SCHEMA tenancy;
REVOKE ALL ON SCHEMA tenancy FROM PUBLIC;

CREATE TABLE tenancy.workspaces (
    workspace_id uuid PRIMARY KEY,
    owner_id text UNIQUE NOT NULL CHECK (
        owner_id <> '' AND owner_id = btrim(owner_id) AND owner_id <> 'legacy-owner'
    ),
    active boolean NOT NULL DEFAULT true
);
CREATE TABLE tenancy.exchange_accounts (
    account_id uuid PRIMARY KEY,
    workspace_id uuid NOT NULL REFERENCES tenancy.workspaces,
    active boolean NOT NULL DEFAULT true
);
CREATE INDEX accounts_by_workspace ON tenancy.exchange_accounts (workspace_id, active);

GRANT USAGE ON SCHEMA tenancy TO scrooge_directory, scrooge_provision;
GRANT INSERT (workspace_id, owner_id) ON tenancy.workspaces TO scrooge_provision;
GRANT SELECT, UPDATE (active) ON tenancy.workspaces, tenancy.exchange_accounts TO scrooge_directory;
GRANT INSERT (account_id, workspace_id) ON tenancy.exchange_accounts TO scrooge_directory;

ALTER TABLE tenancy.workspaces ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenancy.workspaces FORCE ROW LEVEL SECURITY;
ALTER TABLE tenancy.exchange_accounts ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenancy.exchange_accounts FORCE ROW LEVEL SECURITY;

CREATE POLICY provision ON tenancy.workspaces FOR INSERT TO scrooge_provision
    WITH CHECK (active);
-- UPDATE checks the new tuple against SELECT policies too. The owner may see
-- the disabled directory entry, but cannot reactivate it or access its accounts.
CREATE POLICY owned_workspace ON tenancy.workspaces FOR SELECT TO scrooge_directory
    USING (owner_id = current_setting('scrooge.owner', true)
        AND workspace_id = nullif(current_setting('scrooge.workspace', true), '')::uuid);
CREATE POLICY disable_workspace ON tenancy.workspaces FOR UPDATE TO scrooge_directory
    USING (active AND owner_id = current_setting('scrooge.owner', true)
        AND workspace_id = nullif(current_setting('scrooge.workspace', true), '')::uuid)
    WITH CHECK (NOT active);

-- Slot metadata includes revoked IDs. Trading queries must require active slots.
CREATE POLICY owned_accounts ON tenancy.exchange_accounts FOR SELECT TO scrooge_directory
    USING (workspace_id IN (SELECT workspace_id FROM tenancy.workspaces WHERE active));
CREATE POLICY add_account ON tenancy.exchange_accounts FOR INSERT TO scrooge_directory
    WITH CHECK (active AND workspace_id IN (SELECT workspace_id FROM tenancy.workspaces WHERE active));
CREATE POLICY revoke_account ON tenancy.exchange_accounts FOR UPDATE TO scrooge_directory
    USING (active AND workspace_id IN (SELECT workspace_id FROM tenancy.workspaces WHERE active))
    WITH CHECK (NOT active AND workspace_id IN (SELECT workspace_id FROM tenancy.workspaces WHERE active));
COMMIT;
