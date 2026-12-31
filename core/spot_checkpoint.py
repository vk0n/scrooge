"""Offline PostgreSQL checkpoint adapter. No session or exchange entry point."""

from decimal import Decimal, localcontext

from psycopg import sql
from psycopg.rows import dict_row

from core.spot_buyback import DAY, advance, execution_trigger


FIELDS = (
    "as_of", "adaptive_at", "phase", "observed", "goal", "trigger", "execution_trigger",
    "deduction", "adjustment", "directions", "next_at", "next_step",
    "armed_at", "arm_price", "arm_goal", "peak", "peak_at", "rv", "pullback",
)
COLUMNS = sql.SQL(", ").join(map(sql.Identifier, FIELDS))


def observe_sell(db, account_id, swing_id, *, at_ms: int, price: Decimal, directions=None, rv=None):
    """Apply one observation atomically. False means no progress; retry missing data in order."""
    key = (account_id, swing_id)
    if not price.is_finite() or price <= 0 or (rv is not None and (not rv.is_finite() or rv < 0)):
        raise ValueError("Invalid observation")
    with db.transaction(), db.cursor(row_factory=dict_row) as cur, localcontext() as context:
        context.prec = 86
        swing = cur.execute("""
            SELECT initial_goal_pct FROM books.spot_swings
            WHERE account_id=%s AND swing_id=%s AND origin_side='sell'
              AND status IN ('open','partially_closed') FOR UPDATE
        """, key).fetchone()
        if not swing or swing["initial_goal_pct"] is None:
            return False
        opening = cur.execute("""
            SELECT floor(extract(epoch FROM min(a.executed_at))*1000)::bigint AS opened,
                   -sum(a.quantity_delta) AS quantity, sum(q.quantity_delta) AS proceeds
            FROM books.portfolio_transactions a
            JOIN books.portfolio_transactions q USING (account_id,execution_id)
            WHERE a.account_id=%s AND a.swing_id=%s AND a.leg='asset' AND a.quantity_delta<0
              AND q.leg='quote' AND q.asset='USDT'
              AND floor(extract(epoch FROM a.executed_at)*1000) <= %s
        """, (*key, at_ms)).fetchone()
        opened = opening["opened"]
        if opened is None:
            return False
        previous = cur.execute(sql.SQL("""
            SELECT {} FROM books.spot_buybacks WHERE account_id=%s AND swing_id=%s
        """).format(COLUMNS), key).fetchone()
        initial = swing["initial_goal_pct"]
        if previous:
            previous["initial"] = initial
            if at_ms <= previous["as_of"] or at_ms < opened + 14 * DAY:
                return False
        armed = previous and previous["phase"] == "Armed"
        market = {"rv": rv}
        if at_ms >= opened + 14 * DAY and not armed:
            if not directions or len(directions) != 3 or None in directions:
                return False
            if any(isinstance(d, bool) or d not in (-1, 0, 1) for d in directions):
                raise ValueError("Invalid market directions")
            signals = [int(d) for d in directions]
            market.update(directions=signals, adjustment=-sum(signals))
        entry = opening["proceeds"] / opening["quantity"]
        state = advance(previous, opened, entry, initial, market, at_ms, price)
        state["execution_trigger"] = execution_trigger(state, entry)
        values = tuple(state.get(k) for k in FIELDS)
        placeholders = sql.SQL(", ").join(sql.Placeholder() for _ in FIELDS)
        if previous:
            cur.execute(sql.SQL("""
                UPDATE books.spot_buybacks SET ({}) = ({}) WHERE account_id=%s AND swing_id=%s
            """).format(COLUMNS, placeholders), (*values, *key))
        else:
            cur.execute(sql.SQL("""
                INSERT INTO books.spot_buybacks (account_id,swing_id,{}) VALUES (%s,%s,{})
            """).format(COLUMNS, placeholders), (*key, *values))
        return True
