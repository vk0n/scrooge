"""Futures entry sizing from closed Binance Spot BTCUSDT daily bars."""
from math import fsum, isfinite

DAY = 86_400_000
SEED = 1_577_836_800_000  # 2020-01-01 UTC, as in the frozen audit
LABELS = ("Very Low", "Low", "Neutral", "High", "Very High")
WEIGHTS = (.5, .625, .75, .875, 1.)
MARGIN_BUFFER = .95


def margin_limited_quantity(quantity, available_balance, leverage, price, buffer=MARGIN_BUFFER):
    return min(quantity, max(0., available_balance) * leverage * buffer / price)


def allocation(votes, side, *, manual=False):
    if votes is None and side in ("long","short"):
        return "Unavailable", .5 if manual else 0.
    if side not in ("long", "short") or len(votes) != 3 or any(v not in (-1, 0, 1) for v in votes):
        raise ValueError("Invalid Futures regime signal")
    score = sum(votes) * (1 if side == "long" else -1)
    if not manual and not score and any(votes):
        return "Conflict", 0.
    index = max(0, min(4, 2 + score))
    return LABELS[index], WEIGHTS[index]


def daily_outlook(votes):
    result = {"directions": list(votes) if votes is not None else None}
    for side in ("long", "short"):
        label, weight = allocation(votes, side)
        manual_label, manual_weight = allocation(votes, side, manual=True)
        result[side] = dict(label=label, automatic_pct=weight*100,
                            manual_label=manual_label, manual_pct=manual_weight*100)
    return result


def _smooth(values, n, alpha):
    current = fsum(values[:n])/n
    yield current
    for value in values[n:]:
        current = (1-alpha)*current + alpha*value
        yield current


def _sign(x):
    return int(x > 0) - int(x < 0)


def daily_votes(rows, midnight):
    """Yield (effective UTC day in ms, votes) after the EMA50 + 5 day warm-up."""
    if midnight % DAY or len(rows) < 55 or SEED + len(rows)*DAY != midnight:
        raise ValueError("Incomplete BTC daily history")
    closes, plus, minus = [], [], []
    for i, row in enumerate(rows):
        start = SEED + i*DAY
        if int(row[0]) != start or int(row[6]) != start+DAY-1:
            raise ValueError("BTC daily gap or unfinished candle")
        o, h, low, c = map(float, row[1:5])
        if not all(isfinite(x) and low <= x <= h for x in (o,h,low,c)) or low <= 0:
            raise ValueError("Invalid BTC OHLC")
        if i:
            up, down = h-prev_high, prev_low-low
            plus.append(max(0.,up) if up > down else 0.)
            minus.append(max(0.,down) if down > up else 0.)
        prev_high, prev_low = h, low
        closes.append(c)
    ema = list(_smooth(closes,50,2/51))
    # The common ATR denominator cancels from DX and DI direction.
    dm = list(zip(_smooth(plus,14,1/14), _smooth(minus,14,1/14)))
    dx = [100*abs(p-m)/(p+m) if p+m else 0. for p,m in dm]
    adx = list(_smooth(dx,14,1/14))
    for i in range(54,len(rows)):
        direction = _sign(ema[i-49]-ema[i-54])
        trend = direction if direction == _sign(closes[i]-ema[i-49]) else 0
        change = closes[i]-closes[i-20]
        travel = fsum(abs(closes[j]-closes[j-1]) for j in range(i-19,i+1))
        efficiency = _sign(change) if travel and abs(change)/travel >= .3 else 0
        p,m = dm[i-14]
        strength = _sign(p-m) if adx[i-27] >= 25 else 0
        yield SEED+(i+1)*DAY, (trend,efficiency,strength)
