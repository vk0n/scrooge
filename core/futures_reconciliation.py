"""Offline reconciliation of a complete USD-M exit journal and a position snapshot."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, localcontext

from psycopg.rows import dict_row


class UnreconciledTrade(ValueError):
    pass


def _amount(value):
    try:
        n = Decimal(str(value))
    except InvalidOperation as exc:
        raise UnreconciledTrade("Invalid exchange amount") from exc
    with localcontext() as ctx:
        ctx.prec = 40
        if not n.is_finite() or abs(n) >= Decimal("1e20") or n != n.quantize(Decimal("1e-18")):
            raise UnreconciledTrade("Exchange amount exceeds ledger precision")
    return n


def _millis(value):
    if type(value) is not int:
        raise UnreconciledTrade("Expected integer milliseconds")
    return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(milliseconds=value)


def lock_account(cur, account_id, *, allow_pending=False):
    """Serialize recovery, position management and revocation in the same lock order."""
    if not cur.execute("""
        SELECT 1 FROM tenancy.exchange_accounts a JOIN tenancy.workspaces w USING(workspace_id)
        WHERE a.account_id=%s AND a.active AND w.active FOR NO KEY UPDATE OF a FOR SHARE OF w
    """, (account_id,)).fetchone():
        raise UnreconciledTrade("Unavailable account")
    if not allow_pending and cur.execute("""
        SELECT 1 FROM books.futures_requests WHERE account_id=%s AND resolved_at IS NULL
    """, (account_id,)).fetchone():
        raise UnreconciledTrade("Pending request")


def reconcile_exits(db, account_id, trade_id, window, *, snapshot, reason):
    """The first row must be the last opening fill, as in bot.futures._exit_rows."""
    key = (account_id, trade_id)
    with db.transaction(), db.cursor(row_factory=dict_row) as cur, localcontext() as context:
        context.prec = 86
        lock_account(cur, account_id)
        trade = cur.execute("""
            SELECT symbol,side,quantity,entry_price,opened_at,closed_at,entry_order_id,entry_last_fill
            FROM books.futures_trades
            WHERE account_id=%s AND trade_id=%s FOR UPDATE
        """, key).fetchone()
        if not trade or trade["closed_at"] is not None:
            raise UnreconciledTrade("Missing active entry")
        if not window or len(window) >= 1000 or trade["entry_last_fill"] is None:
            raise UnreconciledTrade("Missing or truncated fill window")
        anchor, *fills = window
        if (anchor["id"] != trade["entry_last_fill"] or anchor["orderId"] != trade["entry_order_id"]
                or anchor["symbol"] != trade["symbol"] or anchor["positionSide"] != "BOTH"
                or anchor["side"] != ("BUY" if trade["side"] == "long" else "SELL")
                or _amount(anchor["realizedPnl"]) != 0):
            raise UnreconciledTrade("Opening execution mismatch")
        history = cur.execute("""
            SELECT fill_id,order_id,executed_at,quantity,price,realized_pnl_usdt,fee_usdt,remaining
            FROM books.futures_exits WHERE account_id=%s AND trade_id=%s ORDER BY fill_id
        """, key).fetchall()
        symbol = trade["symbol"]
        long = trade["side"] == "long"
        observed = _millis(snapshot["time"])
        remaining = trade["quantity"]
        previous = trade["opened_at"]
        pending = []
        if len(fills) < len(history):
            raise UnreconciledTrade("Incomplete fill history")
        for index, row in enumerate(fills):
            qty = _amount(row["qty"])
            fee = _amount(row["commission"])
            at = _millis(row["time"])
            if (row["symbol"] != symbol or row["positionSide"] != "BOTH"
                    or row["side"] != ("SELL" if long else "BUY")
                    or not previous <= at <= observed or not 0 < qty <= remaining
                    or fee < 0 or (fee and row["commissionAsset"] != "USDT")
                    or type(row["id"]) is not int or type(row["orderId"]) is not int):
                raise UnreconciledTrade("Invalid exit fill")
            remaining -= qty
            previous = at
            record = dict(fill_id=row["id"], order_id=row["orderId"], executed_at=at,
                          quantity=qty, price=_amount(row["price"]),
                          realized_pnl_usdt=_amount(row["realizedPnl"]), fee_usdt=fee,
                          remaining=remaining)
            if index < len(history):
                if record != history[index]:
                    raise UnreconciledTrade("Conflicting fill history")
            else:
                pending.append(record)
        if (snapshot["symbol"] != symbol or snapshot["positionSide"] != "BOTH"
                or observed < previous or _amount(snapshot["positionAmt"]) != (remaining if long else -remaining)
                or (remaining and _amount(snapshot["entryPrice"]) != trade["entry_price"])):
            raise UnreconciledTrade("Position and fills disagree")
        for record in pending:
            cur.execute("""
                INSERT INTO books.futures_exits
                    (account_id,trade_id,symbol,fill_id,order_id,executed_at,quantity,price,
                     realized_pnl_usdt,fee_usdt,remaining,reason)
                VALUES (%(account)s,%(trade)s,%(symbol)s,%(fill_id)s,%(order_id)s,%(executed_at)s,
                        %(quantity)s,%(price)s,%(realized_pnl_usdt)s,%(fee_usdt)s,%(remaining)s,%(reason)s)
            """, dict(record, account=account_id, trade=trade_id, symbol=symbol, reason=reason))
        if remaining and snapshot.get("markPrice") is not None:
            price = _amount(snapshot["markPrice"])
            existing = cur.execute("""
                SELECT price,remaining FROM books.futures_marks
                WHERE account_id=%s AND trade_id=%s AND observed_at=%s
            """, (*key, observed)).fetchone()
            if existing is None:
                cur.execute("INSERT INTO books.futures_marks VALUES (%s,%s,%s,%s,%s)",
                            (*key, observed, price, remaining))
            elif existing != dict(price=price, remaining=remaining):
                raise UnreconciledTrade("Conflicting mark snapshot")
        return len(pending)
