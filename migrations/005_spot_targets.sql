BEGIN;

-- A target changes independently of custody. A ledger row or a closed
-- Bargain can participate at most once in the target history of its account.
CREATE TABLE books.spot_target_events (
    account_id uuid NOT NULL,
    asset text NOT NULL,
    event_id text NOT NULL,
    applied_at timestamptz NOT NULL,
    event_seq bigint GENERATED ALWAYS AS IDENTITY,
    kind text NOT NULL CHECK (kind IN ('policy','manual','accumulation','settlement')),
    previous_target books.amount NOT NULL CHECK (previous_target >= 0),
    next_target books.amount NOT NULL CHECK (next_target >= 0),
    transaction_id text,
    swing_id text,
    strategy_sell boolean NOT NULL DEFAULT false,
    closing_price books.amount CHECK (closing_price > 0),
    PRIMARY KEY (account_id, event_id),
    UNIQUE (account_id, transaction_id),
    UNIQUE (account_id, swing_id),
    FOREIGN KEY (account_id, asset) REFERENCES books.spot_policies,
    FOREIGN KEY (account_id, transaction_id) REFERENCES books.portfolio_transactions,
    FOREIGN KEY (account_id, swing_id) REFERENCES books.spot_cash_events(account_id, swing_id),
    CHECK ((kind IN ('manual','accumulation')) = (transaction_id IS NOT NULL)),
    CHECK ((kind = 'settlement') = (swing_id IS NOT NULL)),
    CHECK (kind = 'settlement' OR (NOT strategy_sell AND closing_price IS NULL))
);
CREATE INDEX target_replay ON books.spot_target_events(account_id, applied_at, event_seq);

CREATE FUNCTION books.check_target_event() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP <> 'INSERT' THEN
        RAISE EXCEPTION 'Target events are append-only' USING ERRCODE = '23514';
    END IF;
    IF NEW.transaction_id IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM books.portfolio_transactions t
        WHERE t.account_id = NEW.account_id AND t.transaction_id = NEW.transaction_id
          AND t.asset = NEW.asset AND t.executed_at <= NEW.applied_at
          AND t.swing_id IS NULL AND t.destination_custody IS NULL
          AND t.leg IN ('asset','transfer')
          AND (NEW.kind <> 'accumulation' OR (t.leg = 'asset' AND t.quantity_delta > 0))
    ) THEN
        RAISE EXCEPTION 'Invalid target movement' USING ERRCODE = '23514';
    END IF;
    IF NEW.swing_id IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM books.materialized_swings s
        WHERE s.account_id = NEW.account_id AND s.swing_id = NEW.swing_id
          AND s.asset = NEW.asset AND s.closed_at <= NEW.applied_at
          AND (NOT NEW.strategy_sell OR s.origin_side = 'sell')
    ) THEN
        RAISE EXCEPTION 'Invalid target settlement' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER validate_target_event BEFORE INSERT OR UPDATE OR DELETE ON books.spot_target_events
    FOR EACH ROW EXECUTE FUNCTION books.check_target_event();

ALTER TABLE books.spot_target_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE books.spot_target_events FORCE ROW LEVEL SECURITY;
CREATE POLICY own_account ON books.spot_target_events FOR SELECT TO scrooge_preview
    USING (account_id IN (SELECT account_id FROM tenancy.exchange_accounts));
GRANT SELECT ON books.spot_target_events TO scrooge_preview;
COMMIT;
