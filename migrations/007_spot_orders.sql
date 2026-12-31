BEGIN;

-- Offline order journal. One account represents one venue. Exchange order
-- and trade numbers are local to a symbol (only USDT pairs in this preview).
CREATE TABLE books.spot_orders (
    account_id uuid REFERENCES tenancy.exchange_accounts,
    intent_id text CHECK (btrim(intent_id) <> ''),
    client_order_id text NOT NULL CHECK (btrim(client_order_id) <> ''),
    swing_id text,
    asset text NOT NULL CHECK (asset <> 'USDT'),
    side text NOT NULL CHECK (side IN ('buy','sell')),
    source text NOT NULL CHECK (source IN ('manual','strategy')),
    requested_quantity books.amount NOT NULL CHECK (requested_quantity > 0),
    terminal_close boolean NOT NULL DEFAULT false,
    created_at timestamptz NOT NULL,
    CHECK (swing_id IS NOT NULL OR (NOT terminal_close AND (source='manual' OR side='buy'))),
    PRIMARY KEY (account_id,intent_id),
    UNIQUE (account_id,client_order_id),
    UNIQUE (account_id,intent_id,asset),
    FOREIGN KEY (account_id,swing_id) REFERENCES books.spot_swings
);

CREATE TABLE books.spot_order_events (
    account_id uuid,
    intent_id text,
    revision integer CHECK (revision > 0),
    status text NOT NULL,
    occurred_at timestamptz NOT NULL,
    asset text NOT NULL,
    exchange_order_id text CHECK (btrim(exchange_order_id) <> ''),
    outcome text CHECK (outcome IN ('FILLED','CANCELED','REJECTED','EXPIRED')),
    executed_quantity books.amount CHECK (executed_quantity > 0),
    executed_quote books.amount CHECK (executed_quote > 0),
    PRIMARY KEY (account_id,intent_id,revision),
    FOREIGN KEY (account_id,intent_id,asset) REFERENCES books.spot_orders(account_id,intent_id,asset),
    UNIQUE (account_id,asset,exchange_order_id),
    CHECK (CASE WHEN status='fill_confirmed' THEN
        num_nonnulls(exchange_order_id,outcome,executed_quantity,executed_quote)=4
        ELSE num_nonnulls(exchange_order_id,outcome,executed_quantity,executed_quote)=0 END)
);

CREATE TABLE books.spot_order_fills (
    account_id uuid,
    intent_id text NOT NULL,
    asset text,
    trade_id text CHECK (btrim(trade_id) <> ''),
    quantity books.amount NOT NULL CHECK (quantity > 0),
    quote books.amount NOT NULL CHECK (quote > 0),
    fee_asset text,
    fee books.amount NOT NULL DEFAULT 0 CHECK (fee >= 0),
    executed_at timestamptz NOT NULL,
    PRIMARY KEY (account_id,asset,trade_id),
    FOREIGN KEY (account_id,intent_id,asset) REFERENCES books.spot_orders(account_id,intent_id,asset),
    CHECK ((fee > 0) = (fee_asset IS NOT NULL) AND (fee_asset IS NULL OR btrim(fee_asset) <> ''))
);
CREATE INDEX fills_by_intent ON books.spot_order_fills(account_id,intent_id,executed_at);

CREATE FUNCTION books.check_order_event() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    intent books.spot_orders;
    prior books.spot_order_events;
    confirmed books.spot_order_events;
    allowed text[];
BEGIN
    SELECT * INTO STRICT intent FROM books.spot_orders
      WHERE account_id=NEW.account_id AND intent_id=NEW.intent_id FOR UPDATE;
    SELECT * INTO prior FROM books.spot_order_events
      WHERE account_id=NEW.account_id AND intent_id=NEW.intent_id ORDER BY revision DESC LIMIT 1;
    allowed := CASE coalesce(prior.status,'previewed')
        WHEN 'previewed' THEN ARRAY['queueing','queued','failed']
        WHEN 'queueing' THEN ARRAY['queued','processing','failed']
        WHEN 'queued' THEN ARRAY['processing','failed']
        WHEN 'processing' THEN ARRAY['validated','uncertain','failed']
        WHEN 'validated' THEN ARRAY['submitted','uncertain','failed']
        WHEN 'submitted' THEN ARRAY['accepted','uncertain','fill_confirmed','failed','rejected']
        WHEN 'accepted' THEN ARRAY['uncertain','fill_confirmed','failed','rejected']
        WHEN 'uncertain' THEN ARRAY['uncertain','fill_confirmed','failed','rejected']
        WHEN 'fill_confirmed' THEN ARRAY['accounting_error','accounting_updated']
        WHEN 'accounting_error' THEN ARRAY['accounting_error','accounting_updated']
        WHEN 'accounting_updated' THEN ARRAY['filled','partially_filled']
        ELSE ARRAY[]::text[] END;
    IF NEW.revision <> coalesce(prior.revision,0)+1
       OR NEW.occurred_at < coalesce(prior.occurred_at,intent.created_at)
       OR NOT (NEW.status = ANY(allowed)) THEN
        RAISE EXCEPTION 'Invalid order transition' USING ERRCODE='23514';
    END IF;
    IF NEW.status='fill_confirmed' AND (
        NEW.executed_quantity > intent.requested_quantity OR
        (NEW.outcome='FILLED' AND NEW.executed_quantity <> intent.requested_quantity) OR
        NOT EXISTS (
            SELECT 1 FROM books.spot_order_fills
            WHERE account_id=NEW.account_id AND intent_id=NEW.intent_id
            HAVING sum(quantity)=NEW.executed_quantity AND sum(quote)=NEW.executed_quote
               AND min(executed_at) >= intent.created_at AND max(executed_at) <= NEW.occurred_at
        )
    ) THEN
        RAISE EXCEPTION 'Unreconciled exchange totals' USING ERRCODE='23514';
    END IF;
    IF NEW.status IN ('filled','partially_filled') THEN
        SELECT * INTO STRICT confirmed FROM books.spot_order_events
          WHERE account_id=NEW.account_id AND intent_id=NEW.intent_id AND status='fill_confirmed';
        IF (NEW.status='filled') <> (confirmed.outcome='FILLED') THEN
            RAISE EXCEPTION 'Incorrect terminal outcome' USING ERRCODE='23514';
        END IF;
    END IF;
    RETURN NEW;
END $$;

CREATE FUNCTION books.check_order_fill() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    PERFORM 1 FROM books.spot_orders
      WHERE account_id=NEW.account_id AND intent_id=NEW.intent_id FOR UPDATE;
    IF NOT EXISTS (
        SELECT 1 FROM books.spot_order_events e
        JOIN books.spot_order_fills f USING(account_id,intent_id)
        WHERE e.account_id=NEW.account_id AND e.intent_id=NEW.intent_id AND e.status='fill_confirmed'
        GROUP BY e.executed_quantity,e.executed_quote
        HAVING sum(f.quantity)=e.executed_quantity AND sum(f.quote)=e.executed_quote
    ) THEN
        RAISE EXCEPTION 'Missing or inconsistent terminal confirmation' USING ERRCODE='23514';
    END IF;
    RETURN NULL;
END $$;
CREATE CONSTRAINT TRIGGER confirmed_fills AFTER INSERT ON books.spot_order_fills
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION books.check_order_fill();

CREATE FUNCTION books.spot_execution(asset text, trade_id text) RETURNS text
    LANGUAGE sql IMMUTABLE STRICT AS $$
    SELECT 'spot:' || length(asset) || ':' || asset || ':' || trade_id
$$;

CREATE FUNCTION books.post_order() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    intent books.spot_orders;
    bargain books.spot_swings;
    fill books.spot_order_fills;
    execution text;
    sign integer;
    remaining numeric;
BEGIN
    SELECT * INTO STRICT intent FROM books.spot_orders
      WHERE account_id=NEW.account_id AND intent_id=NEW.intent_id;
    sign := CASE intent.side WHEN 'buy' THEN 1 ELSE -1 END;
    -- Serialize postings across Bargains that draw on the same inventory.
    PERFORM 1 FROM tenancy.exchange_accounts WHERE account_id=intent.account_id FOR NO KEY UPDATE;
    IF intent.swing_id IS NOT NULL THEN
        SELECT * INTO STRICT bargain FROM books.spot_swings
          WHERE account_id=intent.account_id AND swing_id=intent.swing_id FOR UPDATE;
    END IF;
    IF bargain.status='closed' OR bargain.asset<>intent.asset
       OR (intent.side=bargain.origin_side AND intent.terminal_close)
       OR (intent.side<>bargain.origin_side AND NOT EXISTS (
           SELECT 1 FROM books.materialized_swings
           WHERE account_id=intent.account_id AND swing_id=intent.swing_id
       )) THEN
        RAISE EXCEPTION 'Invalid Bargain for execution' USING ERRCODE='23514';
    END IF;
    FOR fill IN SELECT * FROM books.spot_order_fills
        WHERE account_id=intent.account_id AND intent_id=intent.intent_id
        ORDER BY executed_at,trade_id
    LOOP
        execution := books.spot_execution(intent.asset,fill.trade_id);
        INSERT INTO books.portfolio_transactions
            (account_id,transaction_id,execution_id,swing_id,leg,asset,custody,quantity_delta,executed_at)
        SELECT intent.account_id,execution || ':' || leg,execution,intent.swing_id,leg,symbol,
               'binance',delta,fill.executed_at
        FROM (VALUES ('asset',intent.asset,sign*fill.quantity),
                     ('quote','USDT',-sign*fill.quote),
                     ('fee',fill.fee_asset,-fill.fee)) legs(leg,symbol,delta)
        WHERE delta<>0;
    END LOOP;
    IF EXISTS (
        SELECT 1 FROM (
            SELECT sum(CASE WHEN custody='binance' THEN quantity_delta ELSE -quantity_delta END)
                OVER (PARTITION BY asset ORDER BY executed_at,posting_seq) AS balance
            FROM books.portfolio_transactions
            WHERE account_id=intent.account_id AND (custody='binance' OR destination_custody='binance')
        ) balances WHERE balance<0
    ) THEN
        RAISE EXCEPTION 'Insufficient settled inventory' USING ERRCODE='23514';
    END IF;
    IF intent.side<>bargain.origin_side THEN
        SELECT -sign * sum(quantity_delta) INTO remaining FROM books.portfolio_transactions
          WHERE account_id=intent.account_id AND swing_id=intent.swing_id AND asset=intent.asset;
        IF intent.terminal_close OR remaining <= 0.0000000001 THEN
            UPDATE books.spot_swings SET status='closed',closed_at=NEW.occurred_at
              WHERE account_id=intent.account_id AND swing_id=intent.swing_id;
        ELSE
            UPDATE books.spot_swings SET status='partially_closed'
              WHERE account_id=intent.account_id AND swing_id=intent.swing_id;
        END IF;
    END IF;
    RETURN NULL;
END $$;
CREATE TRIGGER post_confirmed_order AFTER INSERT ON books.spot_order_events
    FOR EACH ROW WHEN (NEW.status='accounting_updated') EXECUTE FUNCTION books.post_order();
CREATE TRIGGER validate_order_event BEFORE INSERT ON books.spot_order_events
    FOR EACH ROW EXECUTE FUNCTION books.check_order_event();

CREATE FUNCTION books.guard_order() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP <> 'INSERT' THEN
        RAISE EXCEPTION 'Order journal is append-only' USING ERRCODE='23514';
    END IF;
    IF NEW.swing_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM books.spot_swings
        WHERE account_id=NEW.account_id AND swing_id=NEW.swing_id
          AND asset=NEW.asset AND status <> 'closed'
          AND (NOT NEW.terminal_close OR NEW.side<>origin_side)) THEN
        RAISE EXCEPTION 'Invalid Bargain intent' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER validate_order BEFORE INSERT ON books.spot_orders
    FOR EACH ROW EXECUTE FUNCTION books.guard_order();

-- Only apply the extra reconciliation rule to Bargains with a posted order
-- journal. Legacy snapshots may have incomplete execution history.
CREATE FUNCTION books.reconcile_order_cash() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM books.spot_orders o JOIN books.spot_order_events e USING(account_id,intent_id)
        WHERE o.account_id=NEW.account_id AND o.swing_id=NEW.swing_id AND e.status='accounting_updated'
    ) AND NEW.realized_cash_usdt IS DISTINCT FROM (
        SELECT sum(quantity_delta) FROM books.portfolio_transactions
        WHERE account_id=NEW.account_id AND swing_id=NEW.swing_id AND asset='USDT'
    ) THEN
        RAISE EXCEPTION 'Cash settlement differs from posted fills' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER reconcile_order_cash BEFORE INSERT ON books.spot_cash_events
    FOR EACH ROW WHEN (NEW.kind='settlement') EXECUTE FUNCTION books.reconcile_order_cash();

DO $$
DECLARE t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['spot_orders','spot_order_events','spot_order_fills'] LOOP
        EXECUTE format('CREATE TRIGGER immutable BEFORE UPDATE OR DELETE ON books.%I
                        FOR EACH ROW EXECUTE FUNCTION books.guard_order()',t);
        EXECUTE format('ALTER TABLE books.%I ENABLE ROW LEVEL SECURITY',t);
        EXECUTE format('ALTER TABLE books.%I FORCE ROW LEVEL SECURITY',t);
        EXECUTE format('CREATE POLICY own_account ON books.%I FOR SELECT TO scrooge_preview
                        USING (account_id IN (SELECT account_id FROM tenancy.exchange_accounts))',t);
        EXECUTE format('GRANT SELECT ON books.%I TO scrooge_preview',t);
    END LOOP;
END $$;

CREATE VIEW books.spot_order_status WITH (security_invoker=true) AS
SELECT o.account_id,o.intent_id,o.swing_id,o.asset,o.side,o.source,o.requested_quantity,
       o.terminal_close,o.created_at,coalesce(e.status,'previewed') AS status,
       coalesce(e.occurred_at,o.created_at) AS updated_at
FROM books.spot_orders o
LEFT JOIN LATERAL (
    SELECT status,occurred_at FROM books.spot_order_events
    WHERE account_id=o.account_id AND intent_id=o.intent_id ORDER BY revision DESC LIMIT 1
) e ON true;
GRANT SELECT ON books.spot_order_status TO scrooge_preview;
COMMIT;
