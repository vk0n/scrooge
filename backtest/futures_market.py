"""Historical BTC Spot votes for both single runs and rolling Futures replay."""
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from backtest.spot_market_data import BinanceSpotHistoricalAdapter
from core.futures_regime import DAY, daily_votes


@dataclass
class DailyVotes:
    values: dict[int, tuple[int, int, int]]

    @classmethod
    def load(cls, start, end, cache=Path("data/spot_backtest")):
        last = (end - date(1970, 1, 1)).days - 1
        rows = BinanceSpotHistoricalAdapter(cache).daily_candles("BTCUSDT", last)
        votes = cls(dict(daily_votes([row.as_binance_kline() for row in rows], last * DAY)))
        if votes(start) is None:
            raise ValueError("Missing BTCUSDT daily warm-up for Futures replay.")
        return votes

    def __call__(self, timestamp):
        day = date.fromisoformat(str(timestamp)[:10])
        return self.values.get((day - date(1970, 1, 1)).days * DAY)
