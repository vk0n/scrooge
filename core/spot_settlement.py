"""Offline posting of confirmed synthetic Spot orders, without venue access."""

from decimal import Decimal, localcontext

from psycopg.rows import dict_row

from core.spot_book_projection import InvalidLedger, Target
from core.spot_campaigns import complete_level
from core.spot_swing import calculate_settled_economics


def _load_target(cur, pair, at, swing_id=None):
    policy = cur.execute("""
        SELECT target_quantity FROM books.spot_policies
        WHERE account_id=%s AND asset=%s FOR UPDATE
    """, pair).fetchone()
    if not policy or cur.execute("""
        SELECT 1 FROM books.materialized_swings s
        WHERE s.account_id=%s AND s.asset=%s AND s.closed_at IS NOT NULL AND s.swing_id IS DISTINCT FROM %s
          AND NOT EXISTS (SELECT 1 FROM books.spot_target_events e
                          WHERE e.account_id=s.account_id AND e.swing_id=s.swing_id)
    """, (*pair, swing_id)).fetchone():
        raise InvalidLedger("Missing policy or an earlier settlement")

    target = Target()
    for event in cur.execute("""
        SELECT * FROM books.spot_target_replay
        WHERE account_id=%s AND asset=%s ORDER BY applied_at,event_seq
    """, pair):
        if event["applied_at"] > at:
            raise InvalidLedger("Out-of-order Target settlement")
        target.apply(event)
    if target.quantity != policy["target_quantity"]:
        raise InvalidLedger("Incomplete Target history")
    return target


def _standalone(cur, key, order):
    pair = (key[0], order["asset"])
    at = cur.execute("SELECT clock_timestamp() AS at").fetchone()["at"]
    target = _load_target(cur, pair, at)
    accumulation = order["source"] == "strategy"
    fills = cur.execute("""
        SELECT t.transaction_id,t.quantity_delta -
            CASE WHEN f.fee_asset=f.asset THEN f.fee ELSE 0 END AS delta
        FROM books.spot_order_fills f JOIN books.portfolio_transactions t
          ON t.account_id=f.account_id AND t.execution_id=books.spot_execution(f.asset,f.trade_id)
          AND t.leg='asset'
        WHERE f.account_id=%s AND f.intent_id=%s ORDER BY f.executed_at,f.trade_id
    """, key).fetchall()
    if not fills:
        raise InvalidLedger("Missing standalone posting")
    for fill in fills:
        delta = fill["delta"]
        if order["side"] == "buy" and delta <= 0:
            raise InvalidLedger("No acquired inventory")
        if accumulation:
            delta = target.recover(delta, accumulation=True)
        following = max(Decimal(0), target.quantity + delta)
        cur.execute("""
            INSERT INTO books.spot_target_events
                (account_id,asset,event_id,applied_at,kind,previous_target,next_target,transaction_id)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
        """, (*pair, fill["transaction_id"], at, "accumulation" if accumulation else "manual",
              target.quantity, following, fill["transaction_id"]))
        target.quantity = following
    cur.execute("UPDATE books.spot_policies SET target_quantity=%s WHERE account_id=%s AND asset=%s",
                (target.quantity, *pair))


def _settle(cur, swing):
    key = (swing["account_id"], swing["swing_id"])
    pair = (swing["account_id"], swing["asset_symbol"])
    target = _load_target(cur, pair, swing["closed_at"], key[1])

    fills = cur.execute("""
        SELECT o.side,o.terminal_close,f.quantity,f.quote AS quote_quantity,
               f.fee_asset,f.fee AS fee_amount
        FROM books.spot_orders o
        JOIN books.spot_order_fills f USING(account_id,intent_id)
        JOIN books.spot_order_events e USING(account_id,intent_id)
        WHERE o.account_id=%s AND o.swing_id=%s AND e.status='accounting_updated'
        ORDER BY f.executed_at,f.trade_id
    """, key).fetchall()
    for fill in fills:
        if fill.pop("terminal_close"):
            fill["reason"] = {"action_type": "close"}
    economics = calculate_settled_economics(swing, fills)
    if economics["status"] != "closed":
        raise InvalidLedger("Closing fills disagree with Bargain status")
    delta = economics["realized_net_asset_change"]
    cash = economics["realized_cash_gain_quote"]
    net = cur.execute("""
        SELECT sum(quantity_delta) FILTER (WHERE asset=%s) AS quantity,
               sum(quantity_delta) FILTER (WHERE asset='USDT') AS cash,
               count(*) FILTER (WHERE leg='asset') AS fills
        FROM books.portfolio_transactions WHERE account_id=%s AND swing_id=%s
    """, (pair[1], *key)).fetchone()
    if (net["quantity"], net["cash"], net["fills"]) != (delta, cash, len(fills)):
        raise InvalidLedger("Order fills disagree with the Ledger")

    strategy_sell = swing["source"] == "strategy" and swing["origin_side"] == "sell"
    objective = swing["trading_objective"]
    following = target.settle_quantity(delta, strategy_sell, objective)
    reference = "close:" + key[1]
    cur.execute("""
        INSERT INTO books.spot_cash_events
            (account_id,reference_id,kind,applied_at,swing_id,objective,realized_cash_usdt,
             realized_pnl_usdt,retention_pct)
        VALUES (%s,%s,'settlement',%s,%s,%s,%s,%s,
                coalesce((SELECT retention_pct FROM books.spot_cash_policies WHERE account_id=%s),40))
    """, (key[0], reference, swing["closed_at"], key[1], objective, cash,
          economics["realized_pnl_quote"], key[0]))
    cur.execute("""
        INSERT INTO books.spot_target_events
            (account_id,asset,event_id,applied_at,kind,previous_target,next_target,
             swing_id,strategy_sell,closing_price)
        VALUES (%s,%s,%s,%s,'settlement',%s,%s,%s,%s,%s)
    """, (*pair, reference, swing["closed_at"], target.quantity, following,
          key[1], strategy_sell, economics["weighted_closing_price"]))
    if following != target.quantity:
        cur.execute("""
            UPDATE books.spot_policies SET target_quantity=%s WHERE account_id=%s AND asset=%s
        """, (following, *pair))


def account_confirmed_order(db, account_id, intent_id, *, campaign_signal_at_ms=None):
    """Post once. A retry after successful commit returns False without new events."""
    key = (account_id, intent_id)
    with db.transaction(), db.cursor(row_factory=dict_row) as cur, localcontext() as context:
        context.prec = 86
        order = cur.execute("""
            SELECT swing_id,asset,side,source FROM books.spot_orders WHERE account_id=%s AND intent_id=%s FOR UPDATE
        """, key).fetchone()
        if not order:
            raise InvalidLedger("Unknown order")
        latest = cur.execute("""
            SELECT revision,status FROM books.spot_order_events
            WHERE account_id=%s AND intent_id=%s ORDER BY revision DESC LIMIT 1
        """, key).fetchone()
        if latest and latest["status"] in ("filled", "partially_filled"):
            return False
        if not latest or latest["status"] not in ("fill_confirmed", "accounting_error"):
            raise InvalidLedger("Order is not ready for accounting")
        swing_key = (account_id, order["swing_id"])
        if order["swing_id"] is not None and not cur.execute("""
            SELECT 1 FROM books.spot_swing_terms WHERE account_id=%s AND swing_id=%s
        """, swing_key).fetchone():
            raise InvalidLedger("Missing frozen Bargain terms")
        # Stamp the close only after a competing settlement on this account
        # has committed. Target replay follows this timestamp.
        if not cur.execute("""
            SELECT 1 FROM tenancy.exchange_accounts a JOIN tenancy.workspaces w USING(workspace_id)
            WHERE a.account_id=%s AND a.active AND w.active FOR NO KEY UPDATE OF a FOR SHARE OF w
        """, (account_id,)).fetchone():
            raise InvalidLedger("Account unavailable")
        cur.execute("""
            INSERT INTO books.spot_order_events (account_id,intent_id,revision,status,occurred_at,asset)
            VALUES (%s,%s,%s,'accounting_updated',clock_timestamp(),%s)
        """, (*key, latest["revision"] + 1, order["asset"]))
        swing = cur.execute("""
            SELECT s.account_id,s.swing_id,s.asset AS asset_symbol,s.origin_side,s.closed_at,
                   t.objective AS trading_objective,t.source
            FROM books.spot_swings s JOIN books.spot_swing_terms t USING(account_id,swing_id)
            WHERE s.account_id=%s AND s.swing_id=%s
        """, swing_key).fetchone()
        if order["swing_id"] is None:
            _standalone(cur, key, order)
        elif swing["closed_at"] is not None:
            _settle(cur, swing)
        cur.execute("""
            INSERT INTO books.spot_order_events (account_id,intent_id,revision,status,occurred_at,asset)
            SELECT account_id,intent_id,%s,CASE WHEN outcome='FILLED' THEN 'filled' ELSE 'partially_filled' END,
                   clock_timestamp(),asset
            FROM books.spot_order_events WHERE account_id=%s AND intent_id=%s AND status='fill_confirmed'
        """, (latest["revision"] + 2, *key))
        if campaign_signal_at_ms is not None:
            complete_level(db, account_id, order["asset"], signal_at_ms=campaign_signal_at_ms,
                           intent_id=intent_id)
        return True
