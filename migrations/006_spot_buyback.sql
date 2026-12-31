BEGIN;

-- One resumable observation per SELL, plus only changes of Goal.
CREATE TABLE books.spot_buybacks (
    account_id uuid,
    swing_id text,
    as_of bigint NOT NULL,
    adaptive_at bigint NOT NULL,
    phase text NOT NULL CHECK (phase IN ('Static','Adaptive','Armed')),
    observed books.amount NOT NULL CHECK (observed > 0),
    goal books.amount,
    trigger books.amount,
    execution_trigger books.amount,
    deduction integer,
    adjustment integer,
    directions smallint[],
    next_at bigint,
    next_step integer,
    armed_at bigint,
    arm_price books.amount,
    arm_goal books.amount,
    peak books.amount,
    peak_at bigint,
    rv books.amount CHECK (rv >= 0),
    pullback books.amount,
    PRIMARY KEY (account_id, swing_id),
    FOREIGN KEY (account_id, swing_id) REFERENCES books.spot_swings,
    CHECK ((phase = 'Static') = (as_of < adaptive_at)),
    CHECK (phase = 'Static' OR (as_of % 60000 = 0 AND
        num_nonnulls(deduction, adjustment, directions, next_at, next_step) = 5)),
    CHECK (CASE WHEN phase = 'Armed' THEN
        goal IS NULL AND num_nonnulls(armed_at,arm_price,arm_goal,peak,peak_at,pullback) = 6
        AND arm_goal < 0 AND arm_price > 0 AND peak >= greatest(observed,arm_price)
        AND armed_at BETWEEN adaptive_at AND peak_at AND peak_at <= as_of
        AND (rv IS NULL) = (trigger IS NULL)
    ELSE goal IS NOT NULL AND trigger IS NOT NULL
        AND num_nonnulls(armed_at,arm_price,arm_goal,peak,peak_at,pullback,rv) = 0 END)
);
CREATE TABLE books.spot_goal_history (
    account_id uuid,
    swing_id text,
    at bigint,
    goal books.amount NOT NULL,
    trigger books.amount,
    PRIMARY KEY (account_id, swing_id, at),
    FOREIGN KEY (account_id, swing_id) REFERENCES books.spot_buybacks
);

CREATE FUNCTION books.guard_buyback() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    initial books.amount;
    opened bigint;
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'Cannot remove checkpoint' USING ERRCODE = '23514';
    END IF;
    SELECT initial_goal_pct INTO initial FROM books.spot_swings
      WHERE account_id = NEW.account_id AND swing_id = NEW.swing_id
        AND origin_side = 'sell' AND status IN ('open','partially_closed') FOR UPDATE;
    SELECT floor(extract(epoch FROM min(executed_at))*1000) INTO opened
      FROM books.portfolio_transactions
      WHERE account_id = NEW.account_id AND swing_id = NEW.swing_id
        AND leg = 'asset' AND quantity_delta < 0;
    IF initial IS NULL OR opened IS NULL OR NEW.as_of < opened
       OR NEW.adaptive_at <> opened + 1209600000
       OR NEW.goal > initial OR (NEW.phase = 'Static' AND NEW.goal <> initial) THEN
        RAISE EXCEPTION 'Invalid SELL checkpoint' USING ERRCODE = '23514';
    END IF;
    IF TG_OP = 'UPDATE' AND (
        (OLD.account_id, OLD.swing_id, OLD.adaptive_at) IS DISTINCT FROM
        (NEW.account_id, NEW.swing_id, NEW.adaptive_at)
        OR NEW.as_of <= OLD.as_of
        OR NEW.as_of <> CASE WHEN OLD.phase = 'Static'
            THEN ((OLD.adaptive_at + 59999) / 60000) * 60000 ELSE OLD.as_of + 60000 END
        OR (OLD.phase = 'Armed' AND (
            NEW.phase <> 'Armed' OR NEW.peak < OLD.peak
            OR (NEW.armed_at, NEW.arm_price, NEW.arm_goal) IS DISTINCT FROM
               (OLD.armed_at, OLD.arm_price, OLD.arm_goal)))
    ) THEN
        RAISE EXCEPTION 'Invalid checkpoint transition' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER validate_buyback BEFORE INSERT OR UPDATE OR DELETE ON books.spot_buybacks
    FOR EACH ROW EXECUTE FUNCTION books.guard_buyback();

CREATE FUNCTION books.record_goal() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'INSERT' OR (OLD.phase <> 'Armed' AND
        OLD.goal IS DISTINCT FROM coalesce(NEW.goal,NEW.arm_goal)) THEN
        INSERT INTO books.spot_goal_history VALUES
            (NEW.account_id,NEW.swing_id,NEW.as_of,coalesce(NEW.goal,NEW.arm_goal),
             CASE WHEN NEW.phase <> 'Armed' THEN NEW.trigger END);
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER capture_goal AFTER INSERT OR UPDATE ON books.spot_buybacks
    FOR EACH ROW EXECUTE FUNCTION books.record_goal();

CREATE FUNCTION books.guard_goal_history() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Goal history is append-only' USING ERRCODE = '23514';
END $$;
CREATE TRIGGER immutable_goals BEFORE UPDATE OR DELETE ON books.spot_goal_history
    FOR EACH ROW EXECUTE FUNCTION books.guard_goal_history();

CREATE FUNCTION books.guard_swing() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF OLD.status = 'closed' OR
       (OLD.account_id,OLD.swing_id,OLD.asset,OLD.origin_side,OLD.opened_at,OLD.initial_goal_pct)
       IS DISTINCT FROM
       (NEW.account_id,NEW.swing_id,NEW.asset,NEW.origin_side,NEW.opened_at,NEW.initial_goal_pct)
       OR (OLD.status = 'partially_closed' AND NEW.status = 'open')
       OR EXISTS (SELECT 1 FROM books.spot_buybacks b
                  WHERE b.account_id = OLD.account_id AND b.swing_id = OLD.swing_id
                    AND b.as_of > extract(epoch FROM NEW.closed_at)*1000) THEN
        RAISE EXCEPTION 'Invalid Bargain transition' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER validate_swing BEFORE UPDATE ON books.spot_swings
    FOR EACH ROW EXECUTE FUNCTION books.guard_swing();

ALTER TABLE books.spot_buybacks ENABLE ROW LEVEL SECURITY;
ALTER TABLE books.spot_buybacks FORCE ROW LEVEL SECURITY;
ALTER TABLE books.spot_goal_history ENABLE ROW LEVEL SECURITY;
ALTER TABLE books.spot_goal_history FORCE ROW LEVEL SECURITY;
CREATE POLICY own_account ON books.spot_buybacks FOR SELECT TO scrooge_preview
    USING (account_id IN (SELECT account_id FROM tenancy.exchange_accounts));
CREATE POLICY own_account ON books.spot_goal_history FOR SELECT TO scrooge_preview
    USING (account_id IN (SELECT account_id FROM tenancy.exchange_accounts));
GRANT SELECT ON books.spot_buybacks, books.spot_goal_history TO scrooge_preview;
COMMIT;
