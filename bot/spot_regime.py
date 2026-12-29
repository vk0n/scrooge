"""Refresh closed Spot daily candles outside the order and buyback path."""
import threading
import time

import requests

from core.spot_indicators import DAY, SEED, daily_readings
from core.spot_regime import sell_multiplier
from core.spot_buyback import market_reading


def fetch_readings(symbol, day):
    end = day * DAY
    rows = []
    for start in range(SEED, end, 1000 * DAY):
        response = requests.get(
            "https://api.binance.com/api/v3/klines", timeout=(3, 10),
            params=dict(symbol=symbol, interval="1d", startTime=start,
                        endTime=min(start + 1000 * DAY, end) - 1, limit=1000),
        )
        response.raise_for_status()
        rows.extend(response.json())
    if not rows or int(rows[-1][6]) != end - 1:
        raise ValueError("Missing last closed Spot day")
    return daily_readings(rows, btc=symbol == "BTCUSDT")


class SpotDailyCache:
    def __init__(self, logger, stopped):
        self.logger = logger
        self.stopped = stopped
        self.worker = None
        self.cache = {}

    def refresh(self, pairs):
        if not pairs or (self.worker and self.worker.is_alive()):
            return
        day = int(time.time() * 1000) // DAY
        symbols = ["BTCUSDT", *sorted(pairs - {"BTCUSDT"})]
        missing = [s for s in symbols if (s, day) not in self.cache]
        if missing:
            self.worker = threading.Thread(target=self._load, args=(missing, day),
                                           name="spot-daily", daemon=True)
            self.worker.start()

    def _load(self, missing, day):
        cache = self.cache.copy()
        # Binance also returns the scheduled close timestamp for an unfinished bar.
        try:
            response = requests.get("https://api.binance.com/api/v3/time", timeout=(3, 10))
            response.raise_for_status()
            if int(response.json()["serverTime"]) // DAY != day:
                raise ValueError("Host and Binance UTC dates differ")
        except Exception as exc:
            self.logger.warning("spot_daily_clock_unavailable day=%s error=%s", day, exc)
            return
        for symbol in missing:
            if self.stopped.is_set():
                return
            try:
                # The warm-up already contains prior days. Retain them for minute
                # recovery across UTC midnight without fetching inside execution.
                history = fetch_readings(symbol, day)
                cache.update({(symbol, d): row for d, row in history.items()})
            except Exception as exc:
                self.logger.warning("spot_daily_unavailable symbol=%s day=%s error=%s", symbol, day, exc)
        self.cache = cache
        self.logger.info("spot_daily_ready day=%s pairs=%s", day, sum(d == day for _, d in cache))

    def reading(self, symbol, timestamp_ms):
        day = (timestamp_ms + 1) // DAY
        cache = self.cache
        return market_reading(cache.get((symbol, day), {}), cache.get(("BTCUSDT", day), {}), day)

    def multiplier(self, symbol, timestamp_ms):
        day = (timestamp_ms + 1) // DAY
        cache = self.cache
        return sell_multiplier(cache.get((symbol, day), {}), cache.get(("BTCUSDT", day), {}))
