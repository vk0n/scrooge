"""Daily sizing for new Treasury SELL Bargains only."""
import math


def sell_effects(asset, btc):
    """Unavailable fields contribute no adjustment. Directions are raw market directions."""
    def number(row, key):
        raw = row.get(key)
        value = float(raw) if raw not in ("", None) else math.nan
        return value if math.isfinite(value) else math.nan

    rv = number(asset, "rv20")
    adx = number(asset, "adx14")
    change = number(asset, "return20")
    er = math.copysign(number(asset, "er20"), change) if math.isfinite(change) else math.nan
    directions = (number(btc, "ema"), number(asset, "efficiency"), number(asset, "adx"))
    boosts = (rv > 4, 25 <= adx <= 30, er < -.5, directions == (-1, 1, 0))
    cuts = (rv < 4, number(btc, "distance") >= 15, adx < 15, er >= .5, directions == (1, -1, 0))
    labels = ("High volatility", "Directional strength", "Efficient decline", "Market divergence",
              "Low volatility", "BTC extended", "Weak direction", "Efficient rise", "Market divergence")
    return [{"label":label, "factor":2 if i<len(boosts) else .5}
            for i,(label,on) in enumerate(zip(labels, boosts+cuts)) if on]


def sell_multiplier(asset, btc):
    return math.prod(effect["factor"] for effect in sell_effects(asset,btc))


def size_sell_signal(signal, multiplier):
    if not signal or signal["opportunity"] != "sell":
        return signal
    # A level jump sums the ladder, so scale all entries once before allocation.
    tranche = signal["base_tranche_pct"] * multiplier
    return {**signal, "base_tranche_pct": tranche, "final_tranche_pct": tranche,
            "base_tranches_pct": [v * multiplier for v in signal["base_tranches_pct"]],
            "effect_multiplier": multiplier}
