BEGIN;

-- Original entry snapshots are immutable. Legacy closed summaries may lack
-- leverage, commission and fill details; never infer them from today's contract.
ALTER TABLE books.futures_trades
    ADD COLUMN leverage integer CHECK (leverage > 0),
    ADD COLUMN entry_fee_usdt books.amount CHECK (entry_fee_usdt >= 0),
    ADD COLUMN entry_order_id bigint CHECK (entry_order_id > 0),
    ADD COLUMN entry_last_fill bigint CHECK (entry_last_fill >= 0),
    ADD CHECK ((entry_order_id IS NULL) = (entry_last_fill IS NULL)),
    ADD UNIQUE (account_id,symbol,entry_last_fill),
    ADD UNIQUE (account_id,trade_id,symbol);

CREATE TABLE books.futures_exits (
    account_id uuid,
    trade_id text NOT NULL,
    symbol text,
    fill_id bigint CHECK (fill_id >= 0),
    order_id bigint NOT NULL CHECK (order_id > 0),
    executed_at timestamptz NOT NULL,
    quantity books.amount NOT NULL CHECK (quantity > 0),
    price books.amount NOT NULL CHECK (price > 0),
    realized_pnl_usdt books.amount NOT NULL,
    fee_usdt books.amount NOT NULL CHECK (fee_usdt >= 0),
    remaining books.amount NOT NULL CHECK (remaining >= 0),
    reason text NOT NULL CHECK (btrim(reason) <> ''),
    PRIMARY KEY (account_id,symbol,fill_id),
    FOREIGN KEY (account_id,trade_id,symbol) REFERENCES books.futures_trades(account_id,trade_id,symbol)
);
-- Even concurrent submissions cannot branch from the same position size.
CREATE UNIQUE INDEX futures_exit_predecessor
    ON books.futures_exits(account_id,trade_id,(remaining+quantity));

CREATE TABLE books.futures_marks (
    account_id uuid,
    trade_id text,
    observed_at timestamptz,
    price books.amount NOT NULL CHECK (price > 0),
    remaining books.amount NOT NULL CHECK (remaining > 0),
    PRIMARY KEY (account_id,trade_id,observed_at),
    FOREIGN KEY (account_id,trade_id) REFERENCES books.futures_trades
);
CREATE TABLE books.futures_funding (
    account_id uuid,
    trade_id text NOT NULL,
    income_id text CHECK (btrim(income_id) <> ''),
    paid_at timestamptz NOT NULL,
    amount_usdt books.amount NOT NULL,
    PRIMARY KEY (account_id,income_id),
    FOREIGN KEY (account_id,trade_id) REFERENCES books.futures_trades
);
CREATE INDEX funding_by_trade ON books.futures_funding(account_id,trade_id,paid_at);

CREATE FUNCTION books.guard_futures_record() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    entry books.futures_trades;
    last_fill books.futures_exits;
    last_mark timestamptz;
    size_before numeric;
    boundary timestamptz;
BEGIN
    IF TG_OP <> 'INSERT' THEN
        RAISE EXCEPTION 'Futures journal is append-only' USING ERRCODE='23514';
    END IF;
    SELECT * INTO STRICT entry FROM books.futures_trades
      WHERE account_id=NEW.account_id AND trade_id=NEW.trade_id FOR UPDATE;
    SELECT * INTO last_fill FROM books.futures_exits
      WHERE account_id=NEW.account_id AND trade_id=NEW.trade_id ORDER BY remaining LIMIT 1;
    size_before := coalesce(last_fill.remaining,entry.quantity);
    IF TG_TABLE_NAME='futures_funding' THEN
        boundary := coalesce(entry.closed_at,CASE WHEN size_before=0 THEN last_fill.executed_at END);
        IF NEW.paid_at<entry.opened_at OR NEW.paid_at>boundary THEN
            RAISE EXCEPTION 'Funding outside trade interval' USING ERRCODE='23514';
        END IF;
        RETURN NEW;
    END IF;
    IF entry.closed_at IS NOT NULL OR size_before=0 THEN
        RAISE EXCEPTION 'Trade already closed' USING ERRCODE='23514';
    END IF;
    SELECT max(observed_at) INTO last_mark FROM books.futures_marks
      WHERE account_id=NEW.account_id AND trade_id=NEW.trade_id;
    boundary := greatest(entry.opened_at,last_fill.executed_at,last_mark);
    IF TG_TABLE_NAME='futures_marks' THEN
        IF NEW.observed_at<boundary OR NEW.remaining<>size_before THEN
            RAISE EXCEPTION 'Stale mark or position mismatch' USING ERRCODE='23514';
        END IF;
    ELSE
        IF entry.entry_fee_usdt IS NULL OR entry.leverage IS NULL OR entry.entry_last_fill IS NULL
           OR NEW.fill_id<=entry.entry_last_fill OR NEW.order_id=entry.entry_order_id
           OR NEW.executed_at<boundary OR NEW.fill_id<=last_fill.fill_id
           OR NEW.quantity+NEW.remaining<>size_before
           OR (NEW.remaining=0 AND EXISTS (
               SELECT 1 FROM books.futures_funding WHERE account_id=NEW.account_id
               AND trade_id=NEW.trade_id AND paid_at>NEW.executed_at
           )) THEN
            RAISE EXCEPTION 'Unreconciled Futures exit' USING ERRCODE='23514';
        END IF;
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER immutable_entry BEFORE UPDATE OR DELETE ON books.futures_trades
    FOR EACH ROW EXECUTE FUNCTION books.guard_futures_record();
DO $$
DECLARE t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['futures_exits','futures_marks','futures_funding'] LOOP
        EXECUTE format('CREATE TRIGGER guard_record BEFORE INSERT OR UPDATE OR DELETE ON books.%I
                        FOR EACH ROW EXECUTE FUNCTION books.guard_futures_record()',t);
        EXECUTE format('ALTER TABLE books.%I ENABLE ROW LEVEL SECURITY',t);
        EXECUTE format('ALTER TABLE books.%I FORCE ROW LEVEL SECURITY',t);
        EXECUTE format('CREATE POLICY own_account ON books.%I FOR SELECT TO scrooge_preview
                        USING (account_id IN (SELECT account_id FROM tenancy.exchange_accounts))',t);
        EXECUTE format('GRANT SELECT ON books.%I TO scrooge_preview',t);
    END LOOP;
END $$;

CREATE VIEW books.futures_positions WITH (security_invoker=true) AS
SELECT t.account_id,t.trade_id,t.symbol,t.side,t.quantity AS initial_quantity,t.entry_price,
       t.opened_at,t.leverage,t.entry_fee_usdt,
       CASE WHEN t.closed_at IS NOT NULL THEN 0 ELSE coalesce(x.remaining,t.quantity) END AS remaining,
       coalesce(t.closed_at,x.closed_at) AS closed_at,x.exit_reason,x.exit_price,
       CASE WHEN t.closed_at IS NULL THEN coalesce(x.gross,0) END AS realized_pnl_usdt,
       CASE WHEN t.closed_at IS NULL THEN coalesce(x.fees,0) END AS exit_fee_usdt,
       coalesce(t.net_pnl_usdt,
           CASE WHEN x.remaining=0 THEN x.gross-t.entry_fee_usdt-x.fees END) AS net_pnl_usdt,
       f.funding_usdt,m.price AS mark_price,m.observed_at AS mark_at,
       round((m.price-t.entry_price)*m.remaining*CASE t.side WHEN 'long' THEN 1 ELSE -1 END,18)
           AS floating_pnl_usdt
FROM books.futures_trades t
LEFT JOIN LATERAL (
    SELECT min(remaining) AS remaining,max(executed_at) FILTER (WHERE remaining=0) AS closed_at,
           max(reason) FILTER (WHERE remaining=0) AS exit_reason,
           round(sum(quantity*price)/sum(quantity),18) AS exit_price,
           sum(realized_pnl_usdt) AS gross,sum(fee_usdt) AS fees
    FROM books.futures_exits WHERE account_id=t.account_id AND trade_id=t.trade_id
) x ON true
LEFT JOIN LATERAL (
    SELECT sum(amount_usdt) AS funding_usdt FROM books.futures_funding
    WHERE account_id=t.account_id AND trade_id=t.trade_id
) f ON true
LEFT JOIN LATERAL (
    SELECT observed_at,price,remaining FROM books.futures_marks
    WHERE account_id=t.account_id AND trade_id=t.trade_id AND remaining=coalesce(x.remaining,t.quantity)
    ORDER BY observed_at DESC LIMIT 1
) m ON true;
GRANT SELECT ON books.futures_positions TO scrooge_preview;
COMMIT;
