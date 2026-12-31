-- Read models only. All business identifiers are local to an exchange account.
BEGIN;
CREATE SCHEMA books;
REVOKE ALL ON SCHEMA books FROM PUBLIC;
GRANT USAGE ON SCHEMA books TO scrooge_preview;

CREATE DOMAIN books.amount AS numeric(38,18) CHECK (VALUE <> 'NaN'::numeric);
CREATE TABLE books.futures_contracts (
    account_id uuid PRIMARY KEY REFERENCES tenancy.exchange_accounts,
    symbol text NOT NULL,
    leverage integer NOT NULL CHECK (leverage > 0),
    sl_mult books.amount NOT NULL CHECK (sl_mult > 0),
    tp_mult books.amount NOT NULL CHECK (tp_mult > 0)
);
CREATE TABLE books.futures_trades (
    account_id uuid REFERENCES tenancy.exchange_accounts,
    trade_id text NOT NULL,
    symbol text NOT NULL,
    side text NOT NULL CHECK (side IN ('long', 'short')),
    quantity books.amount NOT NULL CHECK (quantity > 0),
    entry_price books.amount NOT NULL CHECK (entry_price > 0),
    opened_at timestamptz NOT NULL,
    closed_at timestamptz CHECK (closed_at >= opened_at),
    net_pnl_usdt books.amount,
    PRIMARY KEY (account_id, trade_id),
    CHECK ((closed_at IS NULL) = (net_pnl_usdt IS NULL))
);
CREATE INDEX futures_trade_history ON books.futures_trades (account_id, closed_at DESC, trade_id);

CREATE TABLE books.spot_policies (
    account_id uuid REFERENCES tenancy.exchange_accounts,
    asset text NOT NULL,
    target_quantity books.amount NOT NULL CHECK (target_quantity >= 0),
    minimum_holding_pct books.amount NOT NULL CHECK (minimum_holding_pct BETWEEN 0 AND 100),
    objective text NOT NULL CHECK (objective IN ('accumulate_cash', 'accumulate_asset')),
    PRIMARY KEY (account_id, asset)
);
CREATE TABLE books.spot_swings (
    account_id uuid REFERENCES tenancy.exchange_accounts,
    swing_id text NOT NULL,
    asset text NOT NULL,
    origin_side text NOT NULL CHECK (origin_side IN ('sell', 'buy')),
    initial_goal_pct books.amount CHECK (initial_goal_pct > 0),
    status text NOT NULL CHECK (status IN ('open','partially_closed','accepting_loss','closed')),
    opened_at timestamptz NOT NULL,
    closed_at timestamptz CHECK (closed_at >= opened_at),
    PRIMARY KEY (account_id, swing_id),
    CHECK ((status = 'closed') = (closed_at IS NOT NULL))
);
CREATE INDEX spot_swing_history ON books.spot_swings (account_id, closed_at DESC, swing_id);

-- Each row represents a settled signed movement. Fees already included in
-- the asset or quote delta must never be posted again as a separate fee leg.
CREATE TABLE books.portfolio_transactions (
    account_id uuid REFERENCES tenancy.exchange_accounts,
    transaction_id text NOT NULL,
    execution_id text,
    swing_id text,
    leg text NOT NULL CHECK (leg IN ('asset', 'quote', 'fee', 'transfer')),
    asset text NOT NULL,
    custody text NOT NULL CHECK (custody IN ('unassigned', 'binance', 'cold_storage')),
    quantity_delta books.amount NOT NULL CHECK (quantity_delta <> 0),
    executed_at timestamptz NOT NULL,
    PRIMARY KEY (account_id, transaction_id),
    FOREIGN KEY (account_id, swing_id) REFERENCES books.spot_swings,
    UNIQUE (account_id, execution_id, leg),
    CHECK ((leg = 'transfer') = (execution_id IS NULL)),
    CHECK (leg <> 'transfer' OR swing_id IS NULL),
    CHECK (leg <> 'fee' OR quantity_delta < 0)
);
CREATE INDEX ledger_history ON books.portfolio_transactions (account_id, executed_at DESC, transaction_id);
CREATE INDEX swing_legs ON books.portfolio_transactions (account_id, swing_id) WHERE leg = 'asset';

-- Validate the final transaction state so posting order within a fill is free.
CREATE FUNCTION books.check_fill() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP <> 'INSERT' THEN
        RAISE EXCEPTION 'Settled movements are append-only' USING ERRCODE = '23514';
    END IF;
    IF NEW.execution_id IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM books.portfolio_transactions a
        JOIN books.portfolio_transactions q USING (account_id, execution_id)
        WHERE a.account_id = NEW.account_id AND a.execution_id = NEW.execution_id
          AND a.leg = 'asset' AND q.leg = 'quote' AND a.asset <> q.asset
          AND a.custody = q.custody AND (a.quantity_delta < 0) <> (q.quantity_delta < 0)
          AND a.swing_id IS NOT DISTINCT FROM NEW.swing_id
          AND q.swing_id IS NOT DISTINCT FROM NEW.swing_id
          AND (a.swing_id IS NULL OR EXISTS (
              SELECT 1 FROM books.spot_swings s
              WHERE s.account_id = a.account_id AND s.swing_id = a.swing_id AND s.asset = a.asset
          ))
    ) THEN
        RAISE EXCEPTION 'Incomplete or inconsistent fill' USING ERRCODE = '23514';
    END IF;
    RETURN NULL;
END $$;
CREATE CONSTRAINT TRIGGER settled_fill
AFTER INSERT OR UPDATE OR DELETE ON books.portfolio_transactions
DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION books.check_fill();

CREATE TABLE books.preferences (
    workspace_id uuid PRIMARY KEY REFERENCES tenancy.workspaces,
    daily_report_enabled boolean NOT NULL,
    notifications_enabled boolean NOT NULL
);
ALTER TABLE books.preferences ENABLE ROW LEVEL SECURITY;
ALTER TABLE books.preferences FORCE ROW LEVEL SECURITY;
CREATE POLICY own_preferences ON books.preferences FOR SELECT TO scrooge_preview
    USING (workspace_id IN (SELECT workspace_id FROM tenancy.workspaces));
GRANT SELECT ON books.preferences TO scrooge_preview;

DO $$
DECLARE t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['futures_contracts','futures_trades','spot_policies',
                             'spot_swings','portfolio_transactions'] LOOP
        EXECUTE format('ALTER TABLE books.%I ENABLE ROW LEVEL SECURITY', t);
        EXECUTE format('ALTER TABLE books.%I FORCE ROW LEVEL SECURITY', t);
        EXECUTE format('CREATE POLICY own_account ON books.%I FOR SELECT TO scrooge_preview
            USING (account_id IN (SELECT account_id FROM tenancy.exchange_accounts))', t);
        EXECUTE format('GRANT SELECT ON books.%I TO scrooge_preview', t);
    END LOOP;
END $$;

-- An opening plan alone never creates exposure. Require a settled opening leg.
CREATE VIEW books.materialized_swings WITH (security_invoker = true) AS
SELECT s.* FROM books.spot_swings s
WHERE EXISTS (
    SELECT 1 FROM books.portfolio_transactions t
    WHERE t.account_id = s.account_id AND t.swing_id = s.swing_id
      AND t.leg = 'asset' AND t.asset = s.asset
      AND ((s.origin_side = 'sell' AND t.quantity_delta < 0)
        OR (s.origin_side = 'buy' AND t.quantity_delta > 0))
);
GRANT SELECT ON books.materialized_swings TO scrooge_preview;
COMMIT;
