BEGIN;

CREATE TABLE books.spot_campaigns (
    account_id uuid,
    asset text,
    settings_revision bigint NOT NULL,
    campaign_id text,
    active_side text CHECK (active_side IN ('sell','buy')),
    highest_completed_level integer NOT NULL CHECK (highest_completed_level>=0),
    last_signal_side text NOT NULL CHECK (last_signal_side IN ('sell','buy','hold')),
    last_signal_level integer NOT NULL CHECK (last_signal_level>=0),
    last_signal_at_ms bigint NOT NULL CHECK (last_signal_at_ms>0),
    campaign_start_target_quantity books.amount CHECK (campaign_start_target_quantity>=0),
    campaign_start_minimum_holding_pct books.amount CHECK (campaign_start_minimum_holding_pct BETWEEN 0 AND 100),
    campaign_start_policy_sellable_reference books.amount CHECK (campaign_start_policy_sellable_reference>=0),
    campaign_start_remaining_sellable_quantity books.amount CHECK (campaign_start_remaining_sellable_quantity>=0),
    remaining_sellable_ratio_at_start books.amount CHECK (remaining_sellable_ratio_at_start>=0),
    campaign_capacity_pct books.amount CHECK (campaign_capacity_pct BETWEEN 0 AND 100),
    full_deploy_threshold_pct books.amount CHECK (full_deploy_threshold_pct BETWEEN 0 AND 100),
    campaign_capacity_quantity books.amount CHECK (campaign_capacity_quantity>=0),
    campaign_consumed_quantity books.amount NOT NULL CHECK (campaign_consumed_quantity>=0),
    campaign_capacity_mode text CHECK (campaign_capacity_mode IN ('normal','full_deploy')),
    last_opening_price books.amount CHECK (last_opening_price>0),
    accumulation_cycle_id text,
    accumulation_active boolean NOT NULL,
    accumulation_highest_completed_level integer NOT NULL CHECK (accumulation_highest_completed_level>=0),
    accumulation_last_signal_level integer NOT NULL CHECK (accumulation_last_signal_level>=0),
    accumulation_last_signal_at_ms bigint NOT NULL,
    last_accumulation_opening_price books.amount CHECK (last_accumulation_opening_price>0),
    accumulation_last_executed_at_ms bigint,
    accumulation_local_low_price books.amount CHECK (accumulation_local_low_price>0),
    accumulation_rearm_started_at_ms bigint,
    PRIMARY KEY (account_id,asset),
    FOREIGN KEY (account_id,asset) REFERENCES books.spot_policies,
    FOREIGN KEY (account_id,settings_revision) REFERENCES books.strategy_settings,
    CHECK ((campaign_id IS NULL)=(active_side IS NULL)),
    CHECK (campaign_consumed_quantity<=coalesce(campaign_capacity_quantity,0)),
    CHECK (campaign_capacity_quantity IS NULL OR active_side IS NOT DISTINCT FROM 'sell'),
    CHECK (accumulation_active=(accumulation_cycle_id IS NOT NULL)),
    CHECK (accumulation_active=(accumulation_local_low_price IS NOT NULL)),
    CHECK (accumulation_last_signal_at_ms=last_signal_at_ms),
    CHECK (accumulation_rearm_started_at_ms IS NULL OR
           (accumulation_active AND accumulation_rearm_started_at_ms<=last_signal_at_ms))
);

-- An order or a Target event can complete a level only once, even after reset.
CREATE TABLE books.spot_campaign_actions (
    account_id uuid,
    asset text NOT NULL,
    cycle_id text NOT NULL,
    level integer NOT NULL CHECK (level>0),
    intent_id text,
    target_event_id text,
    CHECK (num_nonnulls(intent_id,target_event_id)=1),
    UNIQUE (account_id,intent_id),
    UNIQUE (account_id,target_event_id),
    UNIQUE (account_id,asset,cycle_id,level),
    FOREIGN KEY (account_id,asset) REFERENCES books.spot_campaigns,
    FOREIGN KEY (account_id,intent_id,asset) REFERENCES books.spot_orders(account_id,intent_id,asset),
    FOREIGN KEY (account_id,target_event_id) REFERENCES books.spot_target_events
);
CREATE FUNCTION books.guard_campaign_action() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Campaign actions are immutable' USING ERRCODE='23514';
END $$;
CREATE TRIGGER immutable BEFORE UPDATE OR DELETE ON books.spot_campaign_actions
    FOR EACH ROW EXECUTE FUNCTION books.guard_campaign_action();

DO $$
DECLARE t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['spot_campaigns','spot_campaign_actions'] LOOP
        EXECUTE format('ALTER TABLE books.%I ENABLE ROW LEVEL SECURITY',t);
        EXECUTE format('ALTER TABLE books.%I FORCE ROW LEVEL SECURITY',t);
        EXECUTE format('CREATE POLICY own_account ON books.%I FOR SELECT TO scrooge_preview
                        USING (account_id IN (SELECT account_id FROM tenancy.exchange_accounts))',t);
        EXECUTE format('GRANT SELECT ON books.%I TO scrooge_preview',t);
    END LOOP;
END $$;
COMMIT;
