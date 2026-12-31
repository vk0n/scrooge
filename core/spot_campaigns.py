"""PostgreSQL adapter for offline Treasury campaign observations and completed levels."""

from decimal import Decimal

from psycopg import sql
from psycopg.rows import dict_row

from core.spot_progression import initialize_sell_campaign_capacity
from core.spot_signal import evaluate_rolling_24h_opportunity
from core.spot_strategy import transition_spot_accumulation_ladder, transition_spot_strategy_campaign
from core.spot_strategy_config import treasury_strategy_config_from_mapping


FIELDS = (
    "settings_revision", "campaign_id", "active_side", "highest_completed_level",
    "last_signal_side", "last_signal_level", "last_signal_at_ms",
    "campaign_start_target_quantity", "campaign_start_minimum_holding_pct",
    "campaign_start_policy_sellable_reference", "campaign_start_remaining_sellable_quantity",
    "remaining_sellable_ratio_at_start", "campaign_capacity_pct", "full_deploy_threshold_pct",
    "campaign_capacity_quantity", "campaign_consumed_quantity", "campaign_capacity_mode",
    "last_opening_price", "accumulation_cycle_id", "accumulation_active",
    "accumulation_highest_completed_level", "accumulation_last_signal_level",
    "accumulation_last_signal_at_ms", "last_accumulation_opening_price",
    "accumulation_last_executed_at_ms", "accumulation_local_low_price",
    "accumulation_rearm_started_at_ms",
)
COLUMNS = sql.SQL(",").join(map(sql.Identifier, FIELDS))


def _lock(cur, key):
    if not cur.execute("""
        SELECT 1 FROM tenancy.exchange_accounts a JOIN tenancy.workspaces w USING(workspace_id)
        WHERE a.account_id=%s AND a.active AND w.active FOR NO KEY UPDATE OF a FOR SHARE OF w
    """, (key[0],)).fetchone():
        raise ValueError("Account unavailable")
    return cur.execute(sql.SQL("""
        SELECT {} FROM books.spot_campaigns WHERE account_id=%s AND asset=%s FOR UPDATE
    """).format(COLUMNS), key).fetchone()


def observe_campaign(db, account_id, asset, *, current_price, reference_price, current_at_ms, reference_at_ms):
    """Advance both ladders together using one saved settings revision."""
    key = (account_id, asset)
    with db.transaction(), db.cursor(row_factory=dict_row) as cur:
        prior = _lock(cur, key)
        if prior and current_at_ms <= max(prior["last_signal_at_ms"], prior["accumulation_last_executed_at_ms"] or 0):
            return False
        settings = cur.execute("""
            SELECT revision,treasury FROM books.strategy_settings WHERE account_id=%s
            ORDER BY revision DESC LIMIT 1
        """, (account_id,)).fetchone()
        if not settings:
            raise ValueError("Missing account strategy settings")
        config = treasury_strategy_config_from_mapping(settings["treasury"])
        signal = evaluate_rolling_24h_opportunity(
            current_price=current_price, reference_price=reference_price, current_at_ms=current_at_ms,
            reference_at_ms=reference_at_ms, config=config.signal,
        )
        state = transition_spot_strategy_campaign(
            prior, opportunity=signal["opportunity"], signal_level=signal["level"],
            signal_at_ms=current_at_ms, new_campaign_id=f"campaign:{current_at_ms}",
        )
        state = transition_spot_accumulation_ladder(
            state, rolling_change_pct=signal["rolling_change_pct"], accumulation_level=signal["accumulation_level"],
            signal_at_ms=current_at_ms, current_price=current_price, new_cycle_id=f"accumulation:{current_at_ms}",
            rearm_recovery_pct=config.signal.accumulation_rearm_recovery_pct,
            rearm_signal_above_pct=config.signal.accumulation_rearm_signal_above_pct,
            rearm_confirmation_hours=config.signal.accumulation_rearm_confirmation_hours,
        )
        if state["active_side"] == "sell" and state["campaign_capacity_quantity"] is None:
            holding = cur.execute("""
                SELECT p.target_quantity,p.minimum_holding_pct,
                       coalesce(sum(t.quantity_delta) FILTER (WHERE t.destination_custody IS NULL),0) AS quantity,
                       coalesce(sum(CASE WHEN t.custody='binance' THEN t.quantity_delta
                                         WHEN t.destination_custody='binance' THEN -t.quantity_delta
                                         ELSE 0 END),0) AS binance_quantity
                FROM books.spot_policies p LEFT JOIN books.portfolio_transactions t USING(account_id,asset)
                WHERE p.account_id=%s AND p.asset=%s GROUP BY p.account_id,p.asset
            """, key).fetchone()
            if not holding or min(holding["quantity"], holding["binance_quantity"]) < 0:
                raise ValueError("Missing policy or inconsistent inventory")
            if holding["minimum_holding_pct"] < 100:
                state = initialize_sell_campaign_capacity(state, holding, config=config.progression)
        state["settings_revision"] = settings["revision"]
        state["campaign_consumed_quantity"] = state["campaign_consumed_quantity"] or Decimal(0)
        placeholders = sql.SQL(",").join(sql.Placeholder() for _ in FIELDS)
        cur.execute(sql.SQL("""
            INSERT INTO books.spot_campaigns(account_id,asset,{}) VALUES (%s,%s,{})
            ON CONFLICT(account_id,asset) DO UPDATE SET ({})=({})
        """).format(COLUMNS, placeholders, COLUMNS,
                    sql.SQL(",").join(sql.Identifier("excluded", field) for field in FIELDS)),
                    (*key, *(state[field] for field in FIELDS)))
        return True


def complete_level(db, account_id, asset, *, signal_at_ms, intent_id=None, target_event_id=None):
    """Consume the observed level from a posted SELL or a settled accumulation."""
    if (intent_id is None) == (target_event_id is None):
        raise ValueError("Supply exactly one posted action")
    key = (account_id, asset)
    with db.transaction(), db.cursor(row_factory=dict_row) as cur:
        state = _lock(cur, key)
        prior = cur.execute("""
            SELECT asset FROM books.spot_campaign_actions
            WHERE account_id=%s AND (intent_id=%s OR target_event_id=%s)
        """, (account_id, intent_id, target_event_id)).fetchone()
        if prior:
            if prior["asset"] != asset:
                raise ValueError("Action belongs to another asset")
            return False
        if not state or state["last_signal_at_ms"] != signal_at_ms:
            raise ValueError("Campaign observation changed")
        accumulation = cur.execute("""
            SELECT sum(f.quote)/sum(f.quantity) AS price,
                   floor(extract(epoch FROM max(f.executed_at))*1000)::bigint AS at_ms
            FROM books.spot_order_status o JOIN books.spot_order_fills f USING(account_id,intent_id,asset)
            WHERE o.account_id=%s AND o.asset=%s AND o.intent_id=%s AND o.swing_id IS NULL
              AND o.source='strategy' AND o.side='buy' AND o.status IN ('filled','partially_filled')
              AND extract(epoch FROM o.created_at)*1000 >= %s
            HAVING count(*)>0
        """, (*key, intent_id, signal_at_ms)).fetchone()
        if intent_id is not None and not accumulation:
            level = state["last_signal_level"]
            cycle = state["campaign_id"]
            if (state["last_signal_side"] != "sell" or level <= state["highest_completed_level"]
                    or not state["campaign_capacity_quantity"]):
                raise ValueError("No pending SELL level")
            fill = cur.execute("""
                SELECT sum(f.quantity) AS quantity, sum(f.quote)/sum(f.quantity) AS price
                FROM books.spot_order_status o JOIN books.spot_order_fills f USING(account_id,intent_id,asset)
                JOIN books.spot_swings s USING(account_id,swing_id,asset)
                WHERE o.account_id=%s AND o.asset=%s AND o.intent_id=%s AND o.side='sell'
                  AND s.origin_side='sell' AND o.source='strategy' AND o.status IN ('filled','partially_filled')
                  AND (s.settings_revision IS NULL OR s.settings_revision=%s)
                  AND extract(epoch FROM o.created_at)*1000 >= %s
                HAVING count(*)>0
            """, (*key, intent_id, state["settings_revision"], signal_at_ms)).fetchone()
            if not fill:
                raise ValueError("Missing settled strategy SELL")
            cur.execute("""
                UPDATE books.spot_campaigns SET highest_completed_level=%s,last_opening_price=%s,
                    campaign_consumed_quantity=least(campaign_capacity_quantity,campaign_consumed_quantity+%s)
                WHERE account_id=%s AND asset=%s
            """, (level, fill["price"], fill["quantity"], *key))
        else:
            level = state["accumulation_last_signal_level"]
            cycle = state["accumulation_cycle_id"]
            if not cycle or level <= state["accumulation_highest_completed_level"]:
                raise ValueError("No pending accumulation level")
            fill = accumulation or cur.execute("""
                SELECT -q.quantity_delta/t.quantity_delta AS price,
                       floor(extract(epoch FROM t.executed_at)*1000)::bigint AS at_ms
                FROM books.spot_target_events e JOIN books.portfolio_transactions t USING(account_id,transaction_id)
                JOIN books.portfolio_transactions q ON q.account_id=t.account_id AND q.execution_id=t.execution_id
                WHERE e.account_id=%s AND e.asset=%s AND e.event_id=%s AND e.kind='accumulation'
                  AND NOT EXISTS (SELECT 1 FROM books.spot_order_fills f WHERE f.account_id=t.account_id
                                  AND books.spot_execution(f.asset,f.trade_id)=t.execution_id)
                  AND q.leg='quote' AND q.asset='USDT' AND extract(epoch FROM t.executed_at)*1000 >= %s
            """, (*key, target_event_id, signal_at_ms)).fetchone()
            if not fill:
                raise ValueError("Missing settled accumulation")
            cur.execute("""
                UPDATE books.spot_campaigns SET accumulation_highest_completed_level=%s,
                    last_accumulation_opening_price=%s,accumulation_last_executed_at_ms=%s,
                    accumulation_local_low_price=least(accumulation_local_low_price,%s),
                    accumulation_rearm_started_at_ms=NULL WHERE account_id=%s AND asset=%s
            """, (level, fill["price"], fill["at_ms"], fill["price"], *key))
        cur.execute("""
            INSERT INTO books.spot_campaign_actions(account_id,asset,cycle_id,level,intent_id,target_event_id)
            VALUES (%s,%s,%s,%s,%s,%s)
        """, (*key, cycle, level, intent_id, target_event_id))
        return True
