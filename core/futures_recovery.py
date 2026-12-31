"""Offline recovery of USD-M requests. No order submission or cancellation."""

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext

from psycopg.rows import dict_row

from core.futures_management import initialize_management
from core.futures_reconciliation import UnreconciledTrade, _amount, _millis, lock_account, reconcile_exits


TERMINAL = {"FILLED", "EXPIRED", "EXPIRED_IN_MATCH", "CANCELED", "REJECTED"}
STOP_TERMINAL = {"CANCELED", "EXPIRED", "REJECTED", "FINISHED"}


def _require(condition):
    if not condition:
        raise UnreconciledTrade("Incomplete or conflicting recovery evidence")


def _position(cur, account_id, trade_id):
    return cur.execute("""
        SELECT p.*,t.settings_revision,m.sl,m.exit_signal,s.trigger_price,s.checked_at,
               s.status AS stop_status,s.covered_quantity
        FROM books.futures_positions p JOIN books.futures_trades t USING(account_id,trade_id)
        LEFT JOIN books.futures_management m USING(account_id,trade_id)
        LEFT JOIN books.futures_stops s USING(account_id,trade_id)
        WHERE p.account_id=%s AND p.trade_id=%s
    """, (account_id,trade_id)).fetchone()


def read_guard(db, account_id):
    """Report persisted evidence only. Even a clear journal cannot authorize a live entry."""
    with db.cursor(row_factory=dict_row) as cur:
        pending = cur.execute("""
            SELECT kind,trade_id,requested_at,last_seen_at,observed_quantity FROM books.futures_requests
            WHERE account_id=%s AND resolved_at IS NULL
        """, (account_id,)).fetchone()
        positions = cur.execute("""
            SELECT p.trade_id,p.remaining,p.closed_at,p.mark_at,p.exit_reason,m.exit_signal,
                   s.trigger_price,s.status,s.checked_at,s.covered_quantity
            FROM books.futures_positions p
            LEFT JOIN books.futures_management m USING(account_id,trade_id)
            LEFT JOIN books.futures_stops s USING(account_id,trade_id)
            WHERE p.account_id=%s AND (p.closed_at IS NULL OR s.status IN ('NEW','UNCONFIRMED')
                OR p.exit_reason IN ('external_close','adl','liquidation','emergency_stop'))
            ORDER BY p.trade_id
        """, (account_id,)).fetchall()
    issues = set()
    if pending:
        issues.add("pending_" + pending["kind"])
    for row in positions:
        if row["closed_at"]:
            if row["status"] in ("NEW","UNCONFIRMED"):
                issues.add("stop_cleanup_required")
            if row["exit_reason"] in ("external_close","adl","liquidation","emergency_stop"):
                issues.add("external_exit_review")
        else:
            issues.add("position_open")
            if row["exit_signal"]:
                issues.add("exit_signal")
            if (row["status"] != "NEW" or row["covered_quantity"] != row["remaining"]
                    or (row["mark_at"] and row["checked_at"] < row["mark_at"])):
                issues.add("stop_unconfirmed")
    return dict(pending=pending, issues=sorted(issues), stops=positions, live_execution_enabled=False)


def remember_request(db, account_id, trade_id, client_id, *, snapshot, quantity, order_id=None, entry=None):
    """Persist a simulated request before an ambiguous result. Exit requests are reduce-only."""
    with db.transaction(), db.cursor(row_factory=dict_row) as cur:
        lock_account(cur, account_id)
        guard = read_guard(db, account_id)
        _require(not guard["pending"] and snapshot["positionSide"] == "BOTH")
        at = _millis(snapshot["time"])
        qty = _amount(quantity)
        symbol = snapshot["symbol"]
        if entry is not None:
            _require(not guard["issues"] and _amount(snapshot["positionAmt"]) == 0
                     and snapshot["openOrders"] == [] and snapshot["openAlgoOrders"] == []
                     and snapshot["dualSidePosition"] is False and not _position(cur, account_id, trade_id))
            _require(not cur.execute("""
                SELECT 1 FROM books.futures_positions p
                LEFT JOIN books.futures_stops s USING(account_id,trade_id)
                WHERE p.account_id=%s AND greatest(p.closed_at,s.checked_at)>=%s
            """, (account_id, at)).fetchone())
            settings = cur.execute("""
                SELECT revision,office FROM books.strategy_settings WHERE account_id=%s
                ORDER BY revision DESC LIMIT 1
            """, (account_id,)).fetchone()
            _require(settings and settings["office"]["symbol"] == symbol
                     and settings["office"]["leverage"] == snapshot["leverage"])
            side, revision = entry["side"], settings["revision"]
            levels = tuple(_amount(entry[k]) for k in ("sl","tp","liq_price"))
        else:
            p = _position(cur, account_id, trade_id)
            _require(p and p["closed_at"] is None and symbol == p["symbol"] and qty <= p["remaining"]
                     and at >= (p["mark_at"] or p["opened_at"])
                     and _amount(snapshot["entryPrice"]) == p["entry_price"]
                     and _amount(snapshot["positionAmt"]) == (p["remaining"] if p["side"]=="long" else -p["remaining"]))
            side, revision = p["side"], p["settings_revision"]
            levels = (None,None,None)
        _require(revision and qty > 0 and not cur.execute("""
            SELECT 1 FROM books.futures_requests WHERE account_id=%s AND resolved_at>=%s
        """, (account_id,at)).fetchone())
        cur.execute("""
            INSERT INTO books.futures_requests
                (account_id,trade_id,client_id,kind,symbol,side,quantity,requested_at,settings_revision,
                 sl,tp,liq_price,order_id) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, (account_id,trade_id,client_id,"entry" if entry is not None else "exit",
              symbol,side,qty,at,revision,*levels,order_id))


def _open(cur, db, request, fills, snapshot):
    key = (request["account_id"],request["trade_id"])
    quantity = sum(_amount(r["qty"]) for r in fills)
    price = (sum(_amount(r["qty"])*_amount(r["price"]) for r in fills)/quantity).quantize(Decimal("1e-18"))
    fee = sum(_amount(r["commission"]) for r in fills)
    _require(_amount(snapshot["positionAmt"]) == (quantity if request["side"]=="long" else -quantity)
             and abs(_amount(snapshot["entryPrice"])-price) <= Decimal("1e-8"))
    cur.execute("""
        INSERT INTO books.futures_trades
            (account_id,trade_id,symbol,side,quantity,entry_price,opened_at,leverage,entry_fee_usdt,
             entry_order_id,entry_last_fill,settings_revision)
        SELECT account_id,%s,%s,%s,%s,%s,%s,(office->>'leverage')::integer,%s,%s,%s,revision
        FROM books.strategy_settings WHERE account_id=%s AND revision=%s
    """, (key[1],request["symbol"],request["side"],quantity,price,_millis(fills[-1]["time"]),
          fee,fills[-1]["orderId"],fills[-1]["id"],key[0],request["settings_revision"]))
    initialize_management(db,*key,sl=request["sl"],tp=request["tp"],liq_price=request["liq_price"])
    cur.execute("INSERT INTO books.futures_marks VALUES (%s,%s,%s,%s,%s)",
                (*key,_millis(snapshot["time"]),_amount(snapshot["markPrice"]),quantity))


def recover_request(db, account_id, client_id, *, order, window, snapshot):
    """Apply terminal evidence once. For exits supply the complete anchored fill window."""
    with db.transaction(), db.cursor(row_factory=dict_row) as cur, localcontext() as ctx:
        ctx.prec = 86
        lock_account(cur, account_id, allow_pending=True)
        req = cur.execute("""
            SELECT * FROM books.futures_requests WHERE account_id=%s AND client_id=%s FOR UPDATE
        """, (account_id,client_id)).fetchone()
        _require(req)
        opening = req["kind"] == "entry"
        side = "BUY" if (req["side"]=="long") == opening else "SELL"
        at = _millis(snapshot["time"])
        _require(order["clientOrderId"] == client_id and order["symbol"] == snapshot["symbol"] == req["symbol"]
                 and order["positionSide"] == snapshot["positionSide"] == "BOTH" and order["side"] == side
                 and order["reduceOnly"] is (not opening) and order["type"]=="MARKET"
                 and type(order["orderId"]) is int and order["orderId"] > 0
                 and req["order_id"] in (None,order["orderId"]) and at >= req["requested_at"]
                 and _amount(order["origQty"]) == req["quantity"])
        if req["resolved_at"]:
            _require(req["terminal_status"] == order["status"] and req["executed_quantity"] == _amount(order["executedQty"]))
            return False
        executed = _amount(order["executedQty"])
        _require(req["observed_quantity"] <= executed <= req["quantity"]
                 and (not req["last_seen_at"] or at >= req["last_seen_at"]))
        if order["status"] not in TERMINAL:
            _require((order["status"] == "NEW" and executed == 0)
                     or (order["status"] == "PARTIALLY_FILLED" and 0 < executed < req["quantity"]))
            if req["last_seen_at"] == at:
                _require(executed == req["observed_quantity"])
                return False
            cur.execute("""
                UPDATE books.futures_requests SET order_id=%s,last_seen_at=%s,observed_quantity=%s
                WHERE account_id=%s AND client_id=%s
            """, (order["orderId"], at, executed, account_id, client_id))
            return False
        fills = [r for r in window if r["orderId"] == order["orderId"]]
        _require(len(window)<1000 and len({r["id"] for r in fills}) == len(fills)
                 and (not opening or len(window)==len(fills))
                 and executed == sum(_amount(r["qty"]) for r in fills) <= req["quantity"]
                 and (order["status"]!="FILLED" or executed==req["quantity"])
                 and (order["status"]!="REJECTED" or not executed))
        previous = req["requested_at"]
        previous_id = -1
        for row in fills:
            _require(row["symbol"]==req["symbol"] and row["positionSide"]=="BOTH" and row["side"]==side
                     and type(row["id"]) is int and row["id"]>previous_id
                     and previous<=_millis(row["time"])<=at and _amount(row["qty"])>0
                     and _amount(row["price"])>0 and _amount(row["commission"])>=0
                     and (not _amount(row["commission"]) or row["commissionAsset"]=="USDT")
                     and (not opening or _amount(row["realizedPnl"])==0))
            previous, previous_id = _millis(row["time"]), row["id"]
        # Resolve inside the same transaction before reconciliation: the general
        # exit reconciler must never consume fills belonging to a pending request.
        cur.execute("""
            UPDATE books.futures_requests SET order_id=%s,terminal_status=%s,executed_quantity=%s,resolved_at=%s
            WHERE account_id=%s AND client_id=%s
        """, (order["orderId"],order["status"],executed,at,account_id,client_id))
        if opening:
            if executed:
                _open(cur,db,req,fills,snapshot)
            else:
                _require(_amount(snapshot["positionAmt"])==0)
        else:
            p = _position(cur,account_id,req["trade_id"])
            _require(p and abs(_amount(snapshot["positionAmt"])) == p["remaining"]-executed)
            reconcile_exits(db,account_id,req["trade_id"],window,snapshot=snapshot,
                            reason=p["exit_signal"] or "manual_close")
        return True


def remember_stop(db, account_id, trade_id, *, tick_size, snapshot):
    """Freeze the initial mark-price SL before looking up the simulated algo order."""
    with db.transaction(), db.cursor(row_factory=dict_row) as cur, localcontext() as ctx:
        ctx.prec = 86
        lock_account(cur, account_id)
        p = _position(cur,account_id,trade_id)
        _require(p and p["sl"] and not p["closed_at"] and snapshot["symbol"]==p["symbol"]
                 and snapshot["positionSide"]=="BOTH" and _millis(snapshot["time"])==p["mark_at"]
                 and _amount(snapshot["markPrice"])==p["mark_price"])
        short = p["side"]=="short"
        tick = _amount(tick_size)
        _require(tick>0 and _amount(snapshot["positionAmt"])==(-p["remaining"] if short else p["remaining"]))
        trigger = (p["sl"]/tick).to_integral_value(rounding=ROUND_FLOOR if short else ROUND_CEILING)*tick
        liq, mark = _amount(snapshot["liquidationPrice"]), p["mark_price"]
        _require(mark<trigger<liq if short else liq<trigger<mark)
        if p["stop_status"]:
            _require(p["trigger_price"]==trigger)
            return False
        cur.execute("""
            INSERT INTO books.futures_stops(account_id,trade_id,trigger_price,status,checked_at)
            VALUES (%s,%s,%s,'UNCONFIRMED',%s)
        """, (account_id,trade_id,trigger,p["mark_at"]))
        return True


def verify_stop(db, account_id, trade_id, *, info, at_ms):
    """Persist uncertainty on missing/mismatched evidence. Never replace or cancel a stop."""
    with db.transaction(), db.cursor(row_factory=dict_row) as cur:
        lock_account(cur, account_id, allow_pending=True)
        p = _position(cur,account_id,trade_id)
        at = _millis(at_ms)
        _require(p and p["stop_status"] in ("NEW","UNCONFIRMED")
                 and at>p["checked_at"] and at>=(p["closed_at"] or p["mark_at"] or p["opened_at"]))
        status, covered = "UNCONFIRMED", None
        try:
            valid = (info["clientAlgoId"]=="sg"+trade_id and info["symbol"]==p["symbol"]
                     and info["side"]==("BUY" if p["side"]=="short" else "SELL")
                     and info["positionSide"]=="BOTH" and info["orderType"]=="STOP_MARKET"
                     and info["workingType"]=="MARK_PRICE" and info["reduceOnly"] is True
                     and _amount(info["triggerPrice"])==p["trigger_price"])
            if valid and info["algoStatus"] in STOP_TERMINAL:
                status = info["algoStatus"]
            elif valid and info["algoStatus"]=="NEW" and _amount(info["quantity"])==p["remaining"]>0:
                status, covered = "NEW", p["remaining"]
        except (KeyError, TypeError, UnreconciledTrade):
            pass
        cur.execute("""
            UPDATE books.futures_stops SET status=%s,checked_at=%s,covered_quantity=%s
            WHERE account_id=%s AND trade_id=%s
        """, (status,at,covered,account_id,trade_id))
        return status in STOP_TERMINAL if p["closed_at"] else status=="NEW"
