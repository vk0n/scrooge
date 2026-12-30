"""Causal Spot indicators shared by trading and historical research."""
from __future__ import annotations

import numpy as np
import pandas as pd

DAY = 86_400_000
SEED = 1_577_836_800_000  # 2020-01-01 UTC or first listed day
HOUR = 3_600_000
MODELS = ("efficiency", "adx")
BTC_MODELS = ("ema", *MODELS)


def read_bars(path, interval: int) -> pd.DataFrame:
    frame = pd.read_csv(path)
    opened = frame.pop("open_time_ms")
    closed = frame.pop("close_time_ms")
    if (frame.empty or opened.duplicated().any() or not opened.is_monotonic_increasing
            or (opened % interval != 0).any() or (closed != opened + interval - 1).any()):
        raise ValueError(f"Invalid UTC candle grid: {path}")
    prices = frame[["open", "high", "low", "close"]]
    if (not np.isfinite(prices.values).all() or (prices <= 0).any().any()
            or (prices.high < prices.max(axis=1)).any() or (prices.low > prices.min(axis=1)).any()):
        raise ValueError(f"Invalid OHLC: {path}")
    frame.index = pd.Index(closed, name="close_time_ms")
    return frame


def aggregate_hours(frame: pd.DataFrame, hours: int) -> pd.DataFrame:
    """Omit buckets missing any hourly candle, including partial boundaries."""
    size = hours * HOUR
    groups = frame.groupby((frame.index // size + 1) * size - 1)
    bars = groups.agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    return bars.loc[groups.size() == hours]


def _smooth(series: pd.Series, length: int, alpha: float) -> pd.Series:
    """Seed with the first complete SMA. Inputs may have a warm-up prefix."""
    seed = series.rolling(length).mean().first_valid_index()
    if seed is None:
        return pd.Series(np.nan, index=series.index)
    tail = series.loc[seed:].astype(float).copy()
    tail.iloc[0] = series.loc[:seed].tail(length).mean()
    return tail.ewm(alpha=alpha, adjust=False).mean().reindex(series.index)


def _segment(bars: pd.DataFrame, btc: bool) -> pd.DataFrame:
    c, h, low = bars.close, bars.high, bars.low
    out = pd.DataFrame({"close": c})
    for n in (7, 14, 20, 30, 90):
        out[f"return{n}"] = 100 * (c / c.shift(n) - 1)
    for n in (30, 90):
        out[f"drawdown{n}"] = 100 * (c / h.rolling(n).max() - 1)
    if btc:
        for n in (50, 200):
            out[f"ema{n}"] = _smooth(c, n, 2 / (n + 1))
        out["slope"] = 100 * (out.ema50 / out.ema50.shift(5) - 1)
        out["distance"] = 100 * (c / out.ema50 - 1)
        aligned = np.sign(out.distance) == np.sign(out.slope)
        out["ema"] = np.sign(out.slope).where(aligned, 0).where(out.slope.notna())
    out["rv20"] = 100 * np.log(c).diff().rolling(20).std(ddof=0)
    out["rv_rank"] = out.rv20.rolling(180).rank(pct=True) * 100
    travel = c.diff().abs().rolling(20).sum()
    out["er20"] = (c.diff(20).abs() / travel).mask(travel == 0, 0)

    tr = pd.concat([h-low, (h-c.shift()).abs(), (low-c.shift()).abs()], axis=1).max(axis=1)
    tr.iloc[0] = np.nan
    up, down = h.diff(), -low.diff()
    plus = up.where((up > down) & (up > 0), 0).where(up.notna())
    minus = down.where((down > up) & (down > 0), 0).where(down.notna())
    atr = _smooth(tr, 14, 1/14)
    out["atr_pct"] = 100 * atr / c
    pos, neg = _smooth(plus, 14, 1/14), _smooth(minus, 14, 1/14)
    dx = (100 * (pos-neg).abs() / (pos+neg)).mask(pos+neg == 0, 0)
    out["adx14"] = _smooth(dx, 14, 1/14)

    # Direction: +1 up, 0 mixed/range, -1 down. NaN means insufficient data.
    sign = np.sign(out.return20)
    out["efficiency"] = sign.where(out.er20 >= .3, 0).where(out.er20.notna())
    out["adx"] = np.sign(pos-neg).where(out.adx14 >= 25, 0).where(out.adx14.notna())
    return out


def features(bars: pd.DataFrame, interval: int, *, btc: bool = False) -> pd.DataFrame:
    """Reset all lookbacks across missing bars instead of bridging an outage."""
    if bars.empty or not bars.index.is_monotonic_increasing or not bars.index.is_unique:
        raise ValueError("Expected ordered, nonempty unique bars")
    segments = bars.index.to_series().diff().ne(interval).cumsum()
    return pd.concat([_segment(frame, btc) for _, frame in bars.groupby(segments)])


def daily_readings(rows, *, btc=False, include_rv_rank=False):
    """Binance klines keyed by the UTC day on which each reading becomes usable."""
    prices = []
    for row in rows:
        start, end = int(row[0]), int(row[6])
        o, h, low, c = map(float, row[1:5])
        if (start % DAY or end != start + DAY - 1 or not 0 < low <= min(o,c) <= max(o,c) <= h
                or not np.isfinite([o,h,low,c]).all()):
            raise ValueError("Invalid daily Spot candle")
        prices.append((end, o, h, low, c))
    if not prices:
        return {}
    bars = pd.DataFrame(prices, columns=["end","open","high","low","close"]).set_index("end")
    frame = features(bars, DAY, btc=btc)
    frame.index = (frame.index + 1) // DAY
    fields = ["rv20","adx14","er20","return20","efficiency","adx"]
    if include_rv_rank:
        fields.append("rv_rank")
    if btc:
        fields += ["ema","distance","close","ema50"]
    return frame[fields].to_dict("index")


def breadth(assets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Equal weights, fixed basket. Never silently shrink the denominator."""
    returns = pd.DataFrame({a: f.return20 for a, f in assets.items()})
    result = pd.DataFrame({"median20": returns.median(axis=1, skipna=False)})
    for model in MODELS:
        votes = pd.DataFrame({a: f[model] for a, f in assets.items()})
        result[model] = votes.mean(axis=1, skipna=False) * 100
    return result


def at_signal(frame: pd.DataFrame, timestamps, interval: int) -> pd.DataFrame:
    """Only the latest closed bucket is eligible. A missing bucket stays unknown."""
    times = np.asarray(timestamps, dtype=np.int64)
    keys = ((times + 1) // interval) * interval - 1
    return frame.reindex(keys).reset_index(drop=True)
