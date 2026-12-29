"""Refresh public Spot history away from the Futures order and exit path."""
import threading
import time

import pandas as pd
import requests

from core.futures_regime import DAY, SEED, allocation, daily_votes


def fetch(midnight):
    url = "https://api.binance.com/api/v3/"
    def get(endpoint, **params):
        response = requests.get(url+endpoint, params=params, timeout=(3, 10))
        response.raise_for_status()
        return response.json()

    if get("time")["serverTime"]//DAY != midnight//DAY:
        raise ValueError("Exchange UTC day differs from host")
    rows = []
    for start in range(SEED,midnight,1000*DAY):
        rows.extend(get("klines", symbol="BTCUSDT", interval="1d", startTime=start,
                        endTime=midnight-1, limit=1000))
    return dict(daily_votes(rows,midnight))[midnight]


class DailyRegime:
    def __init__(self, logger):
        self.logger = logger
        self.current = None
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._run, name="btc-daily", daemon=True)

    def _run(self):
        while not self.stop.is_set():
            midnight = int(time.time()*1000)//DAY*DAY
            try:
                votes = fetch(midnight)
                self.current = (midnight,votes)
                self.logger.info("futures_daily_regime utc_ms=%s votes=%s long=%s short=%s",
                                 midnight,votes,allocation(votes,"long"),allocation(votes,"short"))
            except Exception as exc:
                self.logger.warning("futures_regime_unavailable new BTCUSDT entries paused: %s",exc)
                self.stop.wait(60)
                continue
            self.stop.wait(max(1, (midnight+DAY)/1000-time.time()))

    def votes(self, timestamp):
        snapshot = self.current
        if snapshot is None:
            return None
        day, votes = snapshot
        event_ms = pd.Timestamp(timestamp).value//1_000_000
        if event_ms//DAY == day//DAY == int(time.time()*1000)//DAY:
            return votes
        return None
