BEGIN;
-- Pending requests survive connection loss. Only a terminal observation may
-- release the account slot. No exchange credentials or response blobs.
CREATE TABLE books.futures_requests (
    account_id uuid REFERENCES tenancy.exchange_accounts,
    client_id text CHECK (btrim(client_id)<>''),
    trade_id text NOT NULL CHECK (btrim(trade_id)<>''),
    kind text NOT NULL CHECK (kind IN ('entry','exit')),
    symbol text NOT NULL,
    side text NOT NULL CHECK (side IN ('long','short')),
    quantity books.amount NOT NULL CHECK (quantity>0),
    requested_at timestamptz NOT NULL,
    settings_revision bigint NOT NULL,
    sl books.amount CHECK (sl>0),
    tp books.amount CHECK (tp>0),
    liq_price books.amount CHECK (liq_price>=0),
    order_id bigint CHECK (order_id>0),
    last_seen_at timestamptz CHECK (last_seen_at>=requested_at),
    observed_quantity books.amount NOT NULL DEFAULT 0 CHECK (observed_quantity BETWEEN 0 AND quantity),
    terminal_status text CHECK (terminal_status IN ('FILLED','EXPIRED','EXPIRED_IN_MATCH','CANCELED','REJECTED')),
    executed_quantity books.amount CHECK (executed_quantity BETWEEN 0 AND quantity),
    resolved_at timestamptz CHECK (resolved_at>=requested_at),
    PRIMARY KEY (account_id,client_id),
    FOREIGN KEY (account_id,settings_revision) REFERENCES books.strategy_settings,
    UNIQUE (account_id,symbol,order_id),
    CHECK (num_nonnulls(sl,tp,liq_price)=CASE WHEN kind='entry' THEN 3 ELSE 0 END),
    CHECK (num_nonnulls(resolved_at,terminal_status,executed_quantity) IN (0,3)),
    CHECK (resolved_at IS NULL OR order_id IS NOT NULL),
    CHECK (resolved_at>=last_seen_at AND executed_quantity>=observed_quantity),
    CHECK (terminal_status<>'FILLED' OR executed_quantity=quantity),
    CHECK (terminal_status<>'REJECTED' OR executed_quantity=0)
);
CREATE UNIQUE INDEX one_pending_request ON books.futures_requests(account_id) WHERE resolved_at IS NULL;
CREATE UNIQUE INDEX one_trade_entry ON books.futures_requests(account_id,trade_id) WHERE kind='entry';

CREATE TABLE books.futures_stops (
    account_id uuid,
    trade_id text,
    trigger_price books.amount NOT NULL CHECK (trigger_price>0),
    status text NOT NULL CHECK (status IN ('UNCONFIRMED','NEW','CANCELED','EXPIRED','REJECTED','FINISHED')),
    checked_at timestamptz NOT NULL,
    covered_quantity books.amount CHECK (covered_quantity>0),
    PRIMARY KEY (account_id,trade_id),
    FOREIGN KEY (account_id,trade_id) REFERENCES books.futures_trades,
    CHECK ((status='NEW')=(covered_quantity IS NOT NULL))
);

CREATE FUNCTION books.guard_recovery() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='DELETE' THEN
        RAISE EXCEPTION 'Cannot remove recovery evidence' USING ERRCODE='23514';
    END IF;
    IF TG_TABLE_NAME='futures_requests' THEN
        IF OLD.resolved_at IS NOT NULL
           OR (NEW.resolved_at IS NULL AND (NEW.order_id IS NULL OR NEW.last_seen_at IS NULL
               OR NEW.last_seen_at<=OLD.last_seen_at))
           OR NEW.observed_quantity<OLD.observed_quantity
           OR (OLD.last_seen_at IS NOT NULL AND (NEW.last_seen_at IS NULL OR NEW.last_seen_at<OLD.last_seen_at))
           OR (OLD.order_id IS NOT NULL AND NEW.order_id IS DISTINCT FROM OLD.order_id)
           OR (to_jsonb(NEW)-ARRAY['resolved_at','terminal_status','executed_quantity','order_id','last_seen_at','observed_quantity'])
              IS DISTINCT FROM (to_jsonb(OLD)-ARRAY['resolved_at','terminal_status','executed_quantity','order_id','last_seen_at','observed_quantity']) THEN
            RAISE EXCEPTION 'Invalid request transition' USING ERRCODE='23514';
        END IF;
    ELSIF (NEW.account_id,NEW.trade_id,NEW.trigger_price) IS DISTINCT FROM
          (OLD.account_id,OLD.trade_id,OLD.trigger_price) OR NEW.checked_at<=OLD.checked_at
          OR OLD.status NOT IN ('NEW','UNCONFIRMED') THEN
        RAISE EXCEPTION 'Invalid stop transition' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END $$;
DO $$
DECLARE t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['futures_requests','futures_stops'] LOOP
        EXECUTE format('CREATE TRIGGER guard_record BEFORE UPDATE OR DELETE ON books.%I
                        FOR EACH ROW EXECUTE FUNCTION books.guard_recovery()',t);
        EXECUTE format('ALTER TABLE books.%I ENABLE ROW LEVEL SECURITY',t);
        EXECUTE format('ALTER TABLE books.%I FORCE ROW LEVEL SECURITY',t);
        EXECUTE format('CREATE POLICY own_account ON books.%I FOR SELECT TO scrooge_preview
                        USING (account_id IN (SELECT account_id FROM tenancy.exchange_accounts))',t);
        EXECUTE format('GRANT SELECT ON books.%I TO scrooge_preview',t);
    END LOOP;
END $$;
COMMIT;
