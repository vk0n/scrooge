BEGIN;
-- A custody move uses one negative source row and carries proportional basis.
-- External non-stable deposits supply their total acquisition cost in USDT.
ALTER TABLE books.portfolio_transactions
    ADD COLUMN entry_cost_usdt books.amount CHECK (entry_cost_usdt >= 0),
    ADD COLUMN destination_custody text CHECK (destination_custody IN ('unassigned','binance','cold_storage')),
    ADD COLUMN posting_seq bigint GENERATED ALWAYS AS IDENTITY,
    ADD CHECK (entry_cost_usdt IS NULL OR (leg = 'transfer' AND quantity_delta > 0)),
    ADD CHECK (destination_custody IS NULL OR
        (leg = 'transfer' AND quantity_delta < 0 AND destination_custody <> custody));
CREATE INDEX spot_replay ON books.portfolio_transactions(account_id, executed_at, posting_seq);

CREATE TABLE books.spot_cash_policies (
    account_id uuid PRIMARY KEY REFERENCES tenancy.exchange_accounts,
    retention_pct books.amount NOT NULL DEFAULT 40 CHECK (retention_pct BETWEEN 0 AND 100)
);

-- Store the economics and percentage at settlement; later rule edits have
-- no effect on past gains. Manual amounts are actual signed uses/credits.
CREATE TABLE books.spot_cash_events (
    account_id uuid REFERENCES tenancy.exchange_accounts,
    reference_id text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('settlement', 'manual_lock', 'release',
        'office_transfer', 'manual_buy', 'manual_bargain_close')),
    applied_at timestamptz NOT NULL,
    swing_id text,
    objective text CHECK (objective IN ('accumulate_cash','accumulate_asset')),
    realized_cash_usdt books.amount,
    realized_pnl_usdt books.amount,
    retention_pct books.amount CHECK (retention_pct BETWEEN 0 AND 100),
    manual_delta books.amount,
    retained_delta books.amount GENERATED ALWAYS AS (
        CASE WHEN kind <> 'settlement' THEN manual_delta
             WHEN objective = 'accumulate_cash' AND realized_pnl_usdt > 0 AND realized_cash_usdt > 0
             THEN round(realized_cash_usdt * retention_pct * 0.01, 18)
             ELSE 0 END
    ) STORED,
    PRIMARY KEY (account_id, reference_id),
    UNIQUE (account_id, swing_id),
    FOREIGN KEY (account_id, swing_id) REFERENCES books.spot_swings,
    CHECK (CASE WHEN kind = 'settlement' THEN
        swing_id IS NOT NULL AND objective IS NOT NULL AND realized_cash_usdt IS NOT NULL
        AND realized_pnl_usdt IS NOT NULL AND retention_pct IS NOT NULL AND manual_delta IS NULL
    ELSE
        swing_id IS NULL AND objective IS NULL AND realized_cash_usdt IS NULL
        AND realized_pnl_usdt IS NULL AND retention_pct IS NULL AND manual_delta IS NOT NULL
        AND CASE WHEN kind = 'office_transfer' THEN manual_delta <> 0
                 WHEN kind = 'manual_lock' THEN manual_delta > 0 ELSE manual_delta < 0 END
    END)
);

CREATE FUNCTION books.check_cash_event() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP <> 'INSERT' THEN
        RAISE EXCEPTION 'Cash events are append-only' USING ERRCODE = '23514';
    END IF;
    IF NEW.kind = 'settlement' AND NOT EXISTS (
        SELECT 1 FROM books.materialized_swings
        WHERE account_id = NEW.account_id AND swing_id = NEW.swing_id
          AND status = 'closed' AND closed_at <= NEW.applied_at
    ) THEN
        RAISE EXCEPTION 'Retention requires a closed Bargain' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER validate_cash_event BEFORE INSERT OR UPDATE OR DELETE ON books.spot_cash_events
    FOR EACH ROW EXECUTE FUNCTION books.check_cash_event();

ALTER TABLE books.spot_cash_policies ENABLE ROW LEVEL SECURITY;
ALTER TABLE books.spot_cash_policies FORCE ROW LEVEL SECURITY;
ALTER TABLE books.spot_cash_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE books.spot_cash_events FORCE ROW LEVEL SECURITY;
CREATE POLICY own_account ON books.spot_cash_policies FOR SELECT TO scrooge_preview
    USING (account_id IN (SELECT account_id FROM tenancy.exchange_accounts));
CREATE POLICY own_account ON books.spot_cash_events FOR SELECT TO scrooge_preview
    USING (account_id IN (SELECT account_id FROM tenancy.exchange_accounts));
GRANT SELECT ON books.spot_cash_policies, books.spot_cash_events TO scrooge_preview;
COMMIT;
