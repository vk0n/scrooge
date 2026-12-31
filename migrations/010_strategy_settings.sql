BEGIN;

-- A revision is a complete pair of strategy documents for a single account.
-- There is no process mode, secret reference or execution permission here.
CREATE TABLE books.strategy_settings (
    account_id uuid REFERENCES tenancy.exchange_accounts,
    revision bigint CHECK (revision > 0),
    saved_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    office jsonb NOT NULL,
    treasury jsonb NOT NULL,
    PRIMARY KEY (account_id,revision),
    CHECK (jsonb_typeof(office)='object' AND jsonb_typeof(treasury)='object'),
    CHECK (office - ARRAY['symbol','strategy_mode','leverage','qty','use_full_balance',
                          'intervals','indicator_inputs','params'] = '{}'::jsonb),
    CHECK (treasury - ARRAY['signal_refresh_seconds','signal','progression'] = '{}'::jsonb),
    CHECK (jsonb_typeof(office->'params') IS NOT DISTINCT FROM 'object'),
    CHECK (jsonb_typeof(treasury->'signal') IS NOT DISTINCT FROM 'object'),
    CHECK (jsonb_typeof(treasury->'progression') IS NOT DISTINCT FROM 'object')
);

CREATE FUNCTION books.guard_settings() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP <> 'INSERT' THEN
        RAISE EXCEPTION 'Strategy revisions are immutable' USING ERRCODE='23514';
    END IF;
    PERFORM 1 FROM tenancy.exchange_accounts a JOIN tenancy.workspaces w USING(workspace_id)
        WHERE a.account_id=NEW.account_id AND a.active AND w.active
        FOR NO KEY UPDATE OF a FOR SHARE OF w;
    IF NOT FOUND OR NEW.revision <> (
        SELECT coalesce(max(revision),0)+1 FROM books.strategy_settings WHERE account_id=NEW.account_id
    ) THEN
        RAISE EXCEPTION 'Invalid strategy revision' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER validate_settings BEFORE INSERT OR UPDATE OR DELETE ON books.strategy_settings
    FOR EACH ROW EXECUTE FUNCTION books.guard_settings();
ALTER TABLE books.strategy_settings ENABLE ROW LEVEL SECURITY;
ALTER TABLE books.strategy_settings FORCE ROW LEVEL SECURITY;
CREATE POLICY own_account ON books.strategy_settings FOR SELECT TO scrooge_preview
    USING (account_id IN (SELECT account_id FROM tenancy.exchange_accounts));
GRANT SELECT ON books.strategy_settings TO scrooge_preview;

-- The version actually used at entry is supplied explicitly. Historical
-- imports without a known revision remain unlinked.
ALTER TABLE books.futures_trades
    ADD COLUMN settings_revision bigint,
    ADD FOREIGN KEY(account_id,settings_revision) REFERENCES books.strategy_settings;
ALTER TABLE books.spot_swings
    ADD COLUMN settings_revision bigint,
    ADD FOREIGN KEY(account_id,settings_revision) REFERENCES books.strategy_settings;

CREATE FUNCTION books.guard_entry_settings() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='UPDATE' THEN
        IF NEW.settings_revision IS DISTINCT FROM OLD.settings_revision THEN
            RAISE EXCEPTION 'Entry revision is immutable' USING ERRCODE='23514';
        END IF;
    ELSIF NEW.settings_revision IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM books.strategy_settings s
        WHERE s.account_id=NEW.account_id AND s.revision=NEW.settings_revision
          AND s.office->>'symbol'=NEW.symbol AND (s.office->>'leverage')::integer=NEW.leverage
    ) THEN
        RAISE EXCEPTION 'Entry does not match Office revision' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER check_trade_settings BEFORE INSERT ON books.futures_trades
    FOR EACH ROW EXECUTE FUNCTION books.guard_entry_settings();
CREATE TRIGGER freeze_bargain_settings BEFORE UPDATE OF settings_revision ON books.spot_swings
    FOR EACH ROW EXECUTE FUNCTION books.guard_entry_settings();
COMMIT;
