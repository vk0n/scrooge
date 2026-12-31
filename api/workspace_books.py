"""Read one account inside the caller's authenticated PostgreSQL transaction."""

from datetime import datetime, timezone
from decimal import Decimal
from uuid import UUID

from psycopg import Connection
from psycopg import sql
from psycopg.rows import dict_row

from api.workspace_settings import read_settings
from core.futures_recovery import read_guard
from core.spot_book_projection import project_spot_book, project_targets
from core.spot_campaigns import COLUMNS as CAMPAIGN_COLUMNS
from core.spot_checkpoint import COLUMNS


def _value(value):
    if isinstance(value, list):
        return [_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _value(item) for key, item in value.items()}
    if isinstance(value, Decimal):
        text = format(value, "f")
        return text.rstrip("0").rstrip(".") if "." in text else text
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    return value


def read_books(db: Connection, account_id: UUID, *, limit: int, offset: int) -> dict:
    """Only explicitly selected fields cross the API boundary. Money stays exact."""
    with db.cursor(row_factory=dict_row) as cursor:
        def rows(sql: str, *, history: bool = False) -> list[dict]:
            params = (account_id, limit, offset) if history else (account_id,)
            cursor.execute(sql, params)
            return [{key: _value(value) for key, value in row.items()} for row in cursor]

        settings = read_settings(db, account_id)
        if settings:
            office = settings["office"]
            contract = dict(symbol=office["symbol"], leverage=office["leverage"],
                            sl_mult=_value(Decimal(str(office["params"]["sl_mult"]))),
                            tp_mult=_value(Decimal(str(office["params"]["tp_mult"]))))
        else:
            contracts = rows("""
                SELECT symbol, leverage, sl_mult, tp_mult FROM books.futures_contracts
                WHERE account_id = %s
            """)
            contract = contracts[0] if contracts else None
        positions = rows("""
            SELECT trade_id,symbol,side,remaining AS quantity,initial_quantity,entry_price,opened_at,
                   leverage,round(remaining*entry_price/leverage,18) AS margin_used,
                   entry_fee_usdt,exit_fee_usdt,realized_pnl_usdt,funding_usdt,
                   mark_price,mark_at,floating_pnl_usdt
            FROM books.futures_positions WHERE account_id = %s AND closed_at IS NULL
            ORDER BY opened_at, trade_id
        """)
        trades = rows("""
            SELECT trade_id,symbol,side,initial_quantity AS quantity,entry_price,opened_at,closed_at,
                   leverage,round(initial_quantity*entry_price/leverage,18) AS margin_used,
                   exit_price,exit_reason,entry_fee_usdt,exit_fee_usdt,realized_pnl_usdt,
                   net_pnl_usdt,funding_usdt,net_pnl_usdt+funding_usdt AS net_with_funding_usdt,
                   round(net_pnl_usdt*100*leverage/(initial_quantity*entry_price),18) AS roi_pct
            FROM books.futures_positions WHERE account_id = %s AND closed_at IS NOT NULL
            ORDER BY closed_at DESC, trade_id LIMIT %s OFFSET %s
        """, history=True)
        results = rows("""
            SELECT count(*) AS closed_trades, count(*) FILTER (WHERE net_pnl_usdt > 0) AS winning_trades,
                   coalesce(sum(net_pnl_usdt), 0) AS net_pnl_usdt
            FROM books.futures_positions WHERE account_id = %s AND closed_at IS NOT NULL
        """)[0]
        selected_trades = {item["trade_id"]: item for item in positions + trades}
        for entry in cursor.execute("""
            SELECT trade_id,settings_revision FROM books.futures_trades
            WHERE account_id=%s AND trade_id=ANY(%s)
        """, (account_id, list(selected_trades))):
            selected_trades[entry["trade_id"]]["settings_revision"] = entry["settings_revision"]
        for item in selected_trades.values():
            item["reductions"] = []
            item["management"] = None
        for state in cursor.execute("""
            SELECT trade_id,revision,observed_at,sl,tp,liq_price,trail_active,trail_price,
                   trail_max,trail_min,exit_signal FROM books.futures_management
            WHERE account_id=%s AND trade_id=ANY(%s)
        """, (account_id, list(selected_trades))):
            selected_trades[state.pop("trade_id")]["management"] = _value(state)
        for fill in cursor.execute("""
            SELECT trade_id,executed_at,quantity,price,remaining,realized_pnl_usdt,fee_usdt,reason
            FROM books.futures_exits WHERE account_id=%s AND trade_id=ANY(%s)
            ORDER BY trade_id,fill_id
        """, (account_id, list(selected_trades))):
            selected_trades[fill.pop("trade_id")]["reductions"].append(_value(fill))
        policies = cursor.execute("""
            SELECT p.asset, p.target_quantity, p.minimum_holding_pct, p.objective,
                   EXISTS (
                       SELECT 1 FROM books.materialized_swings s
                       WHERE s.account_id = p.account_id AND s.asset = p.asset AND s.closed_at IS NOT NULL
                         AND NOT EXISTS (SELECT 1 FROM books.spot_target_events e
                                         WHERE e.account_id = s.account_id AND e.swing_id = s.swing_id)
                   ) AS missing_settlement
            FROM books.spot_policies p WHERE p.account_id = %s ORDER BY p.asset
        """, (account_id,)).fetchall()
        events = cursor.execute("""
            SELECT * FROM books.spot_target_replay WHERE account_id=%s ORDER BY applied_at,event_seq
        """, (account_id,))
        project_targets(events, policies)
        campaigns = rows(sql.SQL("""
            SELECT asset,{} FROM books.spot_campaigns WHERE account_id=%s ORDER BY asset
        """).format(CAMPAIGN_COLUMNS))
        cash = cursor.execute("""
            SELECT coalesce((SELECT retention_pct FROM books.spot_cash_policies WHERE account_id = %s),
                            40::numeric) AS retention_pct,
                   coalesce(sum(retained_delta), 0) AS accrued
            FROM books.spot_cash_events WHERE account_id = %s
        """, (account_id, account_id)).fetchone()
        movements = cursor.execute("""
            SELECT t.asset, t.custody, t.destination_custody, t.entry_cost_usdt, t.quantity_delta,
                   t.leg, t.swing_id, q.quantity_delta AS quote_delta,
                   coalesce(f.quantity_delta, 0) AS quote_fee_delta,
                   s.origin_side = 'sell' AND s.closed_at IS NULL AS open_sell
            FROM books.portfolio_transactions t
            LEFT JOIN books.portfolio_transactions q
              ON q.account_id = t.account_id AND q.execution_id = t.execution_id AND q.leg = 'quote'
            LEFT JOIN books.portfolio_transactions f
              ON f.account_id = t.account_id AND f.execution_id = t.execution_id
             AND f.leg = 'fee' AND f.asset = 'USDT'
            LEFT JOIN books.spot_swings s ON s.account_id = t.account_id AND s.swing_id = t.swing_id
            WHERE t.account_id = %s ORDER BY t.executed_at, t.posting_seq
        """, (account_id,))
        holdings, reserve = project_spot_book(movements, **cash)
        bargains = rows("""
            SELECT swing_id, asset, origin_side, initial_goal_pct, status, opened_at
            FROM books.materialized_swings WHERE account_id = %s AND closed_at IS NULL
            ORDER BY opened_at, swing_id
        """)
        closed = rows("""
            SELECT s.swing_id,s.asset,s.origin_side,s.initial_goal_pct,s.status,s.opened_at,s.closed_at,
                   c.objective,c.realized_cash_usdt,c.realized_pnl_usdt,c.retention_pct,c.retained_delta,
                   e.previous_target,e.next_target
            FROM books.materialized_swings s
            LEFT JOIN books.spot_cash_events c USING(account_id,swing_id)
            LEFT JOIN books.spot_target_events e USING(account_id,swing_id)
            WHERE s.account_id = %s AND s.closed_at IS NOT NULL
            ORDER BY s.closed_at DESC, s.swing_id LIMIT %s OFFSET %s
        """, history=True)
        selected = {row["swing_id"]: row for row in bargains + closed}
        for row in selected.values():
            row["buyback"] = None
        keys = (account_id, list(selected))
        for entry in cursor.execute("""
            SELECT swing_id,settings_revision FROM books.spot_swings
            WHERE account_id=%s AND swing_id=ANY(%s)
        """, keys):
            selected[entry["swing_id"]]["settings_revision"] = entry["settings_revision"]
        for checkpoint in cursor.execute(sql.SQL("""
            SELECT swing_id, {} FROM books.spot_buybacks
            WHERE account_id=%s AND swing_id = ANY(%s)
        """).format(COLUMNS), keys):
            row = selected[checkpoint.pop("swing_id")]
            row["buyback"] = dict(_value(checkpoint), initial=row["initial_goal_pct"], goal_history=[])
        for point in cursor.execute("""
            SELECT swing_id, at, goal, trigger FROM books.spot_goal_history
            WHERE account_id=%s AND swing_id = ANY(%s) ORDER BY swing_id, at
        """, keys):
            state = selected[point.pop("swing_id")]["buyback"]
            state["goal_history"].append(_value({k: v for k, v in point.items() if v is not None}))
        reconciliation = cursor.execute("""
            SELECT (SELECT count(*) FROM books.spot_order_status WHERE account_id=%s
                      AND status IN ('submitted','accepted','uncertain','fill_confirmed','accounting_error'))
                      AS unsettled_orders,
                   (SELECT count(*) FROM books.materialized_swings s WHERE s.account_id=%s
                      AND s.closed_at IS NOT NULL AND NOT EXISTS (
                          SELECT 1 FROM books.spot_cash_events c
                          WHERE c.account_id=s.account_id AND c.swing_id=s.swing_id
                      )) AS missing_cash_settlements
        """, (account_id, account_id)).fetchone()
        if any(reconciliation.values()):
            reserve["spendable"] = None
        orders = rows("""
            SELECT o.intent_id,o.swing_id,o.asset,o.side,o.source,o.requested_quantity,
                   o.terminal_close,o.created_at,o.status,o.updated_at,
                   c.outcome,c.executed_quantity,c.executed_quote
            FROM books.spot_order_status o
            LEFT JOIN books.spot_order_events c ON c.account_id=o.account_id
              AND c.intent_id=o.intent_id AND c.status='fill_confirmed'
            WHERE o.account_id=%s
            ORDER BY updated_at DESC,o.intent_id LIMIT %s OFFSET %s
        """, history=True)
        by_id = {order["intent_id"]: order for order in orders}
        for order in orders:
            order["events"] = []
            order["fills"] = []
        order_keys = (account_id, list(by_id))
        for event in cursor.execute("""
            SELECT intent_id,revision,status,occurred_at FROM books.spot_order_events
            WHERE account_id=%s AND intent_id=ANY(%s) ORDER BY intent_id,revision
        """, order_keys):
            by_id[event.pop("intent_id")]["events"].append(_value(event))
        for fill in cursor.execute("""
            SELECT intent_id,quantity,quote,fee_asset,fee,executed_at FROM books.spot_order_fills
            WHERE account_id=%s AND intent_id=ANY(%s) ORDER BY intent_id,executed_at,trade_id
        """, order_keys):
            by_id[fill.pop("intent_id")]["fills"].append(_value(fill))
        ledger = rows("""
            SELECT transaction_id, execution_id, swing_id, leg, asset, custody, destination_custody,
                   quantity_delta, entry_cost_usdt, executed_at
            FROM books.portfolio_transactions WHERE account_id = %s
            ORDER BY executed_at DESC, transaction_id LIMIT %s OFFSET %s
        """, history=True)
        return {
            "account_id": str(account_id),
            "settings_revision": settings["revision"] if settings else None,
            "office": {"contract": contract, "positions": positions, "guard": _value(read_guard(db,account_id)),
                       "history": trades, "statistics": results},
            "treasury": {
                "policies": [_value(policy) for policy in policies], "bargains": bargains, "history": closed,
                "holdings": [_value(stack) for stack in holdings],
                "vault_reserve": _value(reserve),
                "orders": orders,
                "campaigns": campaigns,
                "reconciliation": reconciliation,
            },
            "ledger": ledger,
            "limit": limit, "offset": offset,
        }
