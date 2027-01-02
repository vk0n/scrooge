"""Daily market observations and persistent SELL Bargain decisions."""
import math
from core.spot_regime import sell_effects

DAY = 86_400_000


def pure_rv_goal(market: dict | None, fallback: float) -> float:
    """Gross SELL goal in percentage points, captured once at the opening signal."""
    rv = (market or {}).get("rv")
    if not isinstance(rv, (int, float)) or isinstance(rv, bool) or not math.isfinite(rv) or rv < 0:
        return fallback
    return min(10.0, max(3.0, 1.5 * rv))


def market_reading(asset, btc, day):
    def value(row, key):
        v = row.get(key)
        return float(v) if v is not None and math.isfinite(v) else None

    directions = [value(btc, "ema"), value(asset, "efficiency"), value(asset, "adx")]
    return dict(day=day, directions=directions, rv=value(asset, "rv20"), effects=sell_effects(asset, btc),
                btc_close=value(btc, "close"), ema=value(btc, "ema50"),
                distance=value(btc, "distance"),
                adjustment=-sum(directions) if None not in directions else None,
                limit=5 if directions[0] == directions[2] == 1 else None)


def advance(previous, opened, entry, initial, market, now, price):
    """Use elapsed time, so retries and missed weekly ticks cannot compound effects."""
    if previous and previous["as_of"] >= now:
        return previous
    initial = previous["initial"] if previous else initial
    first = opened + 14 * DAY
    state = dict(initial=initial, as_of=now, adaptive_at=first, observed=price,
                 phase="Static", goal=initial, trigger=entry*(1-initial/100))
    if now < first:
        return state
    rv = market["rv"]
    if previous and previous["phase"] == "Armed":
        state = dict(previous, as_of=now, observed=price)
    else:
        weeks = (now-first)//(7*DAY)
        blocks, offset = divmod(weeks, 8)
        deduction = (blocks+1)*(4*blocks + offset+1)
        effect = market["adjustment"]
        goal = min(initial, initial-deduction+effect) if effect is not None else None
        state.update(phase="Adaptive", deduction=deduction, adjustment=effect,
                     directions=market["directions"], goal=goal,
                     next_at=first+(weeks+1)*7*DAY, next_step=1+(weeks+1)//8,
                     trigger=entry*(1-goal/100) if goal is not None else None)
        # A gap straight through the original profitable price qualifies immediately.
        if goal is None or goal >= 0 or price > state["trigger"] or price <= entry*(1-initial/100):
            return state
        state.update(phase="Armed", armed_at=now, arm_price=price, arm_goal=goal,
                     goal=None, peak=price, peak_at=now)
    if price > state["peak"]:
        state.update(peak=price, peak_at=now)
    state.update(rv=rv, pullback=100*(1-price/state["peak"]),
                 trigger=state["peak"]*(1-rv/100) if rv is not None else None)
    return state


def record_goal(previous, state):
    """Keep observed Goal changes in the existing live checkpoint, never backfill gaps."""
    def point(snapshot, goal):
        entry = dict(at=snapshot["as_of"], goal=goal)
        if snapshot["phase"] != "Armed" and snapshot.get("trigger") is not None:
            entry["trigger"] = snapshot["trigger"]
        return entry

    history = (previous or {}).get("goal_history", [])
    if not history and previous and previous["phase"] != "Armed":
        history = [point(previous, previous["goal"])]
    if not previous or previous["phase"] != "Armed":
        goal = state.get("arm_goal", state["goal"])
        if not history or history[-1]["goal"] != goal:
            history = [*history, point(state, goal)]
    return dict(state, goal_history=history)


def portfolio_recovery_pct(rows):
    """Weight each asset by marked Target value, using the same priced assets on both sides."""
    deficit = target = 0.
    for quantity, gap, price in rows:
        if quantity and quantity > 0 and price and price > 0:
            target += quantity * price
            deficit += gap * price
    return 100 * deficit / target if target else None


def inventory_settlement(gap, delta):
    """Return new deficit, quantity restored and surplus eligible for Target growth."""
    gap = max(0., gap)
    restored = min(max(delta, 0.), gap)
    return gap + max(-delta, 0.) - restored, restored, max(0., delta - restored)


def execution_trigger(state, entry):
    if (state.get("goal") or 0) < 0:
        return entry * (1 - state["initial"] / 100)
    return state["trigger"]


def buyback_quantity(swing, economics, price, budget, fee, gap):
    """The owner can override timing, never the Bargain's funding or inventory cap."""
    amount = budget / (price*(1+fee))
    if swing["trading_objective"] == "accumulate_cash":
        amount = min(amount, economics["remaining_quantity"] + gap)
    return amount


def buyback_plan(state, swing, economics, price, budget, fee, gap):
    entry = economics["weighted_opening_price"]
    amount = buyback_quantity(swing, economics, price, budget, fee, gap)
    trigger = execution_trigger(state, entry)
    observation = price if state["phase"] == "Static" else state["observed"]
    reached = trigger is not None and max(price, observation) <= trigger
    return dict(eligible=reached and amount > 0, side="buy", quantity=amount,
                reason="insufficient_closing_inventory_or_cash" if reached and amount <= 0 else None,
                favorable_move_pct=100*(1-price/entry), opening_price=entry,
                close_profit_pct=state["goal"], quantity_basis="available_quote",
                profit_threshold_basis="peak_pullback" if state["phase"] == "Armed" else "gross_price_move")
