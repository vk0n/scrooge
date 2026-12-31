BEGIN;

-- The fill ledger owns the position size. These are strategy decisions only.
CREATE TABLE books.futures_management (
    account_id uuid,
    trade_id text,
    revision bigint NOT NULL DEFAULT 1 CHECK (revision>0),
    observed_at timestamptz NOT NULL,
    sl books.amount NOT NULL CHECK (sl>0),
    tp books.amount NOT NULL CHECK (tp>0),
    liq_price books.amount NOT NULL CHECK (liq_price>=0),
    trail_active boolean NOT NULL DEFAULT false,
    trail_price books.amount CHECK (trail_price>0),
    trail_max books.amount CHECK (trail_max>0),
    trail_min books.amount CHECK (trail_min>0),
    exit_signal text CHECK (exit_signal IN ('stop_loss','take_profit','rsi_extreme','liquidation')),
    PRIMARY KEY (account_id,trade_id),
    FOREIGN KEY (account_id,trade_id) REFERENCES books.futures_trades,
    CHECK (trail_active=(trail_price IS NOT NULL)),
    CHECK (num_nonnulls(trail_min,trail_max)=trail_active::integer)
);
ALTER TABLE books.futures_management ENABLE ROW LEVEL SECURITY;
ALTER TABLE books.futures_management FORCE ROW LEVEL SECURITY;
CREATE POLICY own_account ON books.futures_management FOR SELECT TO scrooge_preview
    USING (account_id IN (SELECT account_id FROM tenancy.exchange_accounts));
GRANT SELECT ON books.futures_management TO scrooge_preview;

CREATE FUNCTION books.guard_management() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    entry books.futures_trades;
BEGIN
    IF TG_OP='DELETE' THEN
        RAISE EXCEPTION 'Cannot delete strategy state' USING ERRCODE='23514';
    END IF;
    SELECT * INTO STRICT entry FROM books.futures_trades
        WHERE account_id=NEW.account_id AND trade_id=NEW.trade_id FOR UPDATE;
    IF entry.closed_at IS NOT NULL OR NEW.observed_at<entry.opened_at OR EXISTS (
        SELECT 1 FROM books.futures_exits WHERE account_id=entry.account_id AND trade_id=entry.trade_id
        AND (remaining=0 OR executed_at>NEW.observed_at)
    ) THEN
        RAISE EXCEPTION 'Inactive or stale position' USING ERRCODE='23514';
    END IF;
    IF TG_OP='INSERT' THEN
        IF NEW.revision<>1 OR NEW.trail_active OR NEW.exit_signal IS NOT NULL
           OR (entry.side='long' AND NOT (NEW.sl<entry.entry_price AND entry.entry_price<NEW.tp))
           OR (entry.side='short' AND NOT (NEW.tp<entry.entry_price AND entry.entry_price<NEW.sl)) THEN
            RAISE EXCEPTION 'Invalid initial protection' USING ERRCODE='23514';
        END IF;
    ELSE
        IF (OLD.account_id,OLD.trade_id,OLD.sl,OLD.liq_price) IS DISTINCT FROM
           (NEW.account_id,NEW.trade_id,NEW.sl,NEW.liq_price)
           OR NEW.revision<>OLD.revision+1 OR NEW.observed_at<=OLD.observed_at
           OR OLD.exit_signal IS NOT NULL OR (OLD.trail_active AND NOT NEW.trail_active)
           OR NEW.trail_max<OLD.trail_max OR NEW.trail_min>OLD.trail_min
           OR NOT EXISTS (
               SELECT 1 FROM books.futures_positions p WHERE p.account_id=NEW.account_id
               AND p.trade_id=NEW.trade_id AND p.mark_at=NEW.observed_at AND p.closed_at IS NULL
           ) THEN
            RAISE EXCEPTION 'Invalid strategy transition' USING ERRCODE='23514';
        END IF;
    END IF;
    IF NEW.trail_active AND (
        (entry.side='long' AND (NEW.trail_max IS NULL OR NEW.trail_price>=NEW.trail_max))
        OR (entry.side='short' AND (NEW.trail_min IS NULL OR NEW.trail_price<=NEW.trail_min))
    ) THEN
        RAISE EXCEPTION 'Invalid trailing price' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER validate_management BEFORE INSERT OR UPDATE OR DELETE ON books.futures_management
    FOR EACH ROW EXECUTE FUNCTION books.guard_management();
COMMIT;
