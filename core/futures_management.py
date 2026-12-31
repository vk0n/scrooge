"""Offline Office recovery. No exchange client, order dispatch or runtime configuration."""

from psycopg.rows import dict_row

from core.futures_reconciliation import UnreconciledTrade, _millis, lock_account, reconcile_exits


def _lock(cur, key):
    lock_account(cur, key[0])
    entry = cur.execute("""
        SELECT opened_at,settings_revision,leverage,entry_fee_usdt
        FROM books.futures_trades WHERE account_id=%s AND trade_id=%s FOR UPDATE
    """, key).fetchone()
    if not entry or entry["leverage"] is None or entry["entry_fee_usdt"] is None:
        raise UnreconciledTrade("Incomplete or unavailable entry")
    return entry


def initialize_management(db, account_id, trade_id, *, sl, tp, liq_price):
    """Store the entry decision once, never rebuild it from current settings."""
    key = (account_id, trade_id)
    with db.transaction(), db.cursor(row_factory=dict_row) as cur:
        entry = _lock(cur, key)
        cur.execute("""
            INSERT INTO books.futures_management(account_id,trade_id,observed_at,sl,tp,liq_price)
            VALUES (%s,%s,%s,%s,%s,%s)
        """, (*key, entry["opened_at"], sl, tp, liq_price))


def restore_management(db, account_id, trade_id, window, *, snapshot, reason):
    """Reconcile fills first. A verified flat position has no management state to resume."""
    key = (account_id, trade_id)
    with db.transaction(), db.cursor(row_factory=dict_row) as cur:
        entry = _lock(cur, key)
        reconcile_exits(db, *key, window, snapshot=snapshot, reason=reason)
        row = cur.execute("""
            SELECT p.symbol,p.side,p.remaining AS size,p.entry_price AS entry,p.closed_at,p.mark_at,
                   p.mark_price,p.floating_pnl_usdt AS unrealized_pnl,m.revision,m.observed_at,
                   m.sl,m.tp,m.liq_price,m.trail_active,m.trail_price,m.trail_max,m.trail_min,m.exit_signal
            FROM books.futures_positions p LEFT JOIN books.futures_management m USING(account_id,trade_id)
            WHERE p.account_id=%s AND p.trade_id=%s
        """, key).fetchone()
        if row["closed_at"] is not None:
            return None
        if (not row["revision"] or snapshot.get("markPrice") is None
                or row["mark_at"] != _millis(snapshot["time"]) or row["mark_at"] <= row["observed_at"]):
            raise UnreconciledTrade("Missing protection or fresh position evidence")
        return dict(row, account_id=str(account_id), trade_id=trade_id, leverage=entry["leverage"],
                    settings_revision=entry["settings_revision"])


def save_decision(db, account_id, trade_id, *, restored, decision):
    """Persist a personal engine decision only against the snapshot it evaluated."""
    key = (account_id, trade_id)
    if (restored["account_id"] != str(account_id) or restored["trade_id"] != trade_id
            or restored["exit_signal"] is not None):
        raise UnreconciledTrade("Management requires reconciliation")
    with db.transaction(), db.cursor(row_factory=dict_row) as cur:
        _lock(cur, key)
        state = cur.execute("""
            SELECT m.*,p.side FROM books.futures_management m
            JOIN books.futures_positions p USING(account_id,trade_id)
            WHERE m.account_id=%s AND m.trade_id=%s AND m.revision=%s AND m.exit_signal IS NULL
              AND p.closed_at IS NULL AND p.mark_at=%s AND p.remaining=%s
        """, (*key, restored["revision"], restored["mark_at"], restored["size"])).fetchone()
        if not state or (decision is not None and decision.side != state["side"]):
            raise UnreconciledTrade("Stale or incompatible management decision")
        if decision is not None:
            if decision.event_code in ("trail_activated", "trail_moved"):
                if state["trail_active"] != (decision.event_code == "trail_moved"):
                    raise UnreconciledTrade("Unexpected trailing transition")
                anchor = "trail_max" if state["side"] == "long" else "trail_min"
                updates = decision.position_updates
                state[anchor] = updates[anchor]
                state["trail_price"] = updates["trail_price"]
                state["trail_active"] = True
                if decision.event_code == "trail_moved":
                    state["tp"] = updates["tp"]
            else:
                state["exit_signal"] = decision.reason
        cur.execute("""
            UPDATE books.futures_management SET revision=revision+1,observed_at=%(mark_at)s,
                tp=%(tp)s,trail_active=%(trail_active)s,trail_price=%(trail_price)s,
                trail_max=%(trail_max)s,trail_min=%(trail_min)s,exit_signal=%(exit_signal)s
            WHERE account_id=%(account_id)s AND trade_id=%(trade_id)s
        """, dict(state, mark_at=restored["mark_at"]))
