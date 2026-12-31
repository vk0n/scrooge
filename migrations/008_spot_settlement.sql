BEGIN;

-- Legacy snapshots lack these fields. Only an explicitly recorded objective
-- and source may authorize automatic settlement of a synthetic Bargain.
CREATE TABLE books.spot_swing_terms (
    account_id uuid,
    swing_id text,
    objective text NOT NULL CHECK (objective IN ('accumulate_asset','accumulate_cash')),
    source text NOT NULL CHECK (source IN ('strategy','manual')),
    PRIMARY KEY (account_id,swing_id),
    FOREIGN KEY (account_id,swing_id) REFERENCES books.spot_swings
);
ALTER TABLE books.spot_swing_terms ENABLE ROW LEVEL SECURITY;
ALTER TABLE books.spot_swing_terms FORCE ROW LEVEL SECURITY;
CREATE POLICY own_account ON books.spot_swing_terms FOR SELECT TO scrooge_preview
    USING (account_id IN (SELECT account_id FROM tenancy.exchange_accounts));
GRANT SELECT ON books.spot_swing_terms TO scrooge_preview;

CREATE FUNCTION books.freeze_swing_terms() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP <> 'INSERT' THEN
        RAISE EXCEPTION 'Bargain terms are immutable' USING ERRCODE='23514';
    END IF;
    PERFORM 1 FROM books.spot_swings WHERE account_id=NEW.account_id
        AND swing_id=NEW.swing_id AND status='open' FOR UPDATE;
    IF NOT FOUND OR EXISTS (SELECT 1 FROM books.spot_orders
        WHERE account_id=NEW.account_id AND swing_id=NEW.swing_id)
        OR EXISTS (SELECT 1 FROM books.materialized_swings
        WHERE account_id=NEW.account_id AND swing_id=NEW.swing_id) THEN
        RAISE EXCEPTION 'Missing pre-order terms' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER freeze_terms BEFORE INSERT OR UPDATE OR DELETE ON books.spot_swing_terms
    FOR EACH ROW EXECUTE FUNCTION books.freeze_swing_terms();

-- Readers and the offline settlement adapter replay the same Target events.
CREATE VIEW books.spot_target_replay WITH (security_invoker=true) AS
SELECT e.account_id,e.applied_at,e.event_seq,e.asset,e.kind,e.previous_target,e.next_target,
       e.strategy_sell,e.closing_price,c.objective,c.realized_cash_usdt AS cash_gain,
       r.net_asset,r.net_quote,
       t.quantity_delta + CASE WHEN f.asset=t.asset THEN f.quantity_delta ELSE 0 END AS net_quantity,
       CASE WHEN t.leg='transfer' THEN t.entry_cost_usdt
            ELSE -q.quantity_delta - CASE WHEN f.asset='USDT' THEN f.quantity_delta ELSE 0 END
       END AS acquisition_cost
FROM books.spot_target_events e
LEFT JOIN books.portfolio_transactions t
    ON t.account_id=e.account_id AND t.transaction_id=e.transaction_id
LEFT JOIN books.portfolio_transactions q
    ON q.account_id=t.account_id AND q.execution_id=t.execution_id AND q.leg='quote'
LEFT JOIN books.portfolio_transactions f
    ON f.account_id=t.account_id AND f.execution_id=t.execution_id AND f.leg='fee'
LEFT JOIN books.spot_cash_events c ON c.account_id=e.account_id AND c.swing_id=e.swing_id
LEFT JOIN LATERAL (
    SELECT sum(quantity_delta) FILTER (WHERE asset=e.asset) AS net_asset,
           sum(quantity_delta) FILTER (WHERE asset='USDT') AS net_quote
    FROM books.portfolio_transactions
    WHERE account_id=e.account_id AND swing_id=e.swing_id
) r ON true;
CREATE INDEX spot_settlement_legs ON books.portfolio_transactions(account_id,swing_id)
    WHERE swing_id IS NOT NULL;
GRANT SELECT ON books.spot_target_replay TO scrooge_preview;

-- A close with frozen terms must include both effects in the same transaction.
CREATE FUNCTION books.require_settlement() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM books.spot_swing_terms t
        WHERE t.account_id=NEW.account_id AND t.swing_id=NEW.swing_id
          AND NOT EXISTS (
              SELECT 1 FROM books.spot_cash_events c
              JOIN books.spot_target_events e USING(account_id,swing_id)
              WHERE c.account_id=t.account_id AND c.swing_id=t.swing_id AND c.objective=t.objective
                AND e.strategy_sell=(t.source='strategy' AND NEW.origin_side='sell')
          )
    ) THEN
        RAISE EXCEPTION 'Incomplete Bargain settlement' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END $$;
CREATE CONSTRAINT TRIGGER complete_settlement AFTER UPDATE ON books.spot_swings
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW WHEN (NEW.status='closed')
    EXECUTE FUNCTION books.require_settlement();
COMMIT;
