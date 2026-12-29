"""Independent UTC windows for the standard Spot and realtime Futures engines."""
from __future__ import annotations

import argparse
import calendar
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from statistics import mean, median

import yaml

from backtest.spot_engine import SpotPortfolioBacktester, equal_weight_start
from backtest.spot_market_data import BinanceSpotHistoricalAdapter, SpotHistoricalDataset
from backtest.spot_reporting import build_spot_backtest_report
from backtest.spot_scenario import SpotBacktestScenario, load_spot_backtest_scenario
from backtest.futures_market import DailyVotes


def windows(start: date, end: date, days: int = 365, step: str = "daily"):
    """Yield complete [start, end) windows. Month-end starts retain their anchor."""
    if days <= 0 or step not in ("daily", "monthly") or (end - start).days < days:
        raise ValueError("Expected a positive window fitting the requested UTC range and a daily or monthly step.")
    current = start
    length = timedelta(days=days)
    while current + length <= end:
        yield current, current + length
        if step == "daily":
            current += timedelta(days=1)
        else:
            year, month = current.year + current.month // 12, current.month % 12 + 1
            current = date(year, month, min(start.day, calendar.monthrange(year, month)[1]))


def midnight(day):
    return datetime.combine(day, datetime.min.time(), tzinfo=UTC)


@dataclass
class SpotReplay:
    scenario: SpotBacktestScenario
    dataset: SpotHistoricalDataset
    per_asset_usdt: float | None = None

    def __call__(self, start, end):
        scenario = replace(self.scenario, start=midnight(start), end=midnight(end))
        if self.per_asset_usdt is not None:
            scenario = equal_weight_start(scenario, self.dataset, self.per_asset_usdt)
        result = SpotPortfolioBacktester(scenario, self.dataset).run()
        report = build_spot_backtest_report(result)
        portfolio = report["portfolio"]
        bargains = report["bargain_analysis"]["overview"]
        return dict(initial_value=portfolio["starting_treasury_value"],
                    final_value=portfolio["final_treasury_value"], return_pct=portfolio["total_return_pct"],
                    max_drawdown_pct=portfolio["maximum_treasury_drawdown_pct"],
                    hodl_pct=portfolio["hodl_return_pct"], profit_factor=bargains["profit_factor"],
                    marked_pnl=bargains["net_pnl_quote"], open_bargains=report["swings"]["still_open"],
                    recovery_gap_pct=portfolio["recovery_gap_pct"])


@dataclass
class FuturesReplay:
    config: dict
    events: Path
    ranges: list
    votes: DailyVotes | None

    @classmethod
    def load(cls, path, events, start, end, cache):
        from backtest.reporting import _build_market_event_day_ranges

        config = yaml.safe_load(path.read_text())
        if (config.get("live") or config.get("strategy_mode") != "realtime"
                or config.get("execution_mode", "simulated") != "simulated"):
            raise ValueError("Futures Rolling requires a realtime, simulated backtest config.")
        ranges = _build_market_event_day_ranges(events)
        covered = {day for day, _, _ in ranges}
        for offset in range((end - start).days):
            day = start + timedelta(days=offset)
            if day.isoformat() not in covered:
                raise ValueError(f"Missing Futures event day: {day}")
        votes = None
        if config["symbol"].upper() == "BTCUSDT":
            votes = DailyVotes.load(start, end, cache)
        return cls(config, events, ranges, votes)

    def __call__(self, start, end):
        from backtest.reporting import _run_window_backtest
        import pandas as pd

        cfg = self.config
        balance = float(cfg["initial_balance"])
        final, change, wins, dd = _run_window_backtest(
            mode="market_events", df=None, market_event_path=self.events, market_event_day_ranges=self.ranges,
            window_start=pd.Timestamp(start), window_end=pd.Timestamp(end), start_balance=balance,
            strategy_kwargs=dict(cfg["params"], symbol=cfg["symbol"], qty=cfg.get("qty"),
                                 leverage=cfg["leverage"], use_full_balance=cfg["use_full_balance"],
                                 regime_votes=self.votes),
            symbol=cfg["symbol"], candle_interval=cfg["intervals"]["small"], intervals=cfg["intervals"],
            strategy_mode="realtime", execution_mode="simulated", indicator_inputs=cfg.get("indicator_inputs"),
            runtime_mode="backtest",
        )
        return dict(initial_value=balance, final_value=final, return_pct=change,
                    win_rate_pct=wins, max_drawdown_pct=dd)


def _init_worker(replay):
    global _replay
    _replay = replay


def _run_window(pair):
    return _replay(*pair)


def run(replay, periods, output, workers=1):
    periods = list(periods)
    if not periods or workers < 1:
        raise ValueError("Expected at least one window and one worker.")
    output.parent.mkdir(parents=True, exist_ok=True)
    returns = []
    with output.open("x", newline="") as stream:
        def write(results):
            for index, ((start, end), result) in enumerate(zip(periods, results, strict=True)):
                row = dict(start=start, end_exclusive=end, **result)
                if not index:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                returns.append(result["return_pct"])
                print(f"{index+1}/{len(periods)} {start} {returns[-1]:+.2f}%", flush=True)

        if workers == 1:
            write(replay(*pair) for pair in periods)
        else:
            with ProcessPoolExecutor(min(workers, len(periods)), initializer=_init_worker,
                                     initargs=(replay,)) as pool:
                write(pool.map(_run_window, periods))
    print(f"Mean return {mean(returns):+.2f}% · Median return {median(returns):+.2f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", choices=["spot", "futures"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True, help="Exclusive UTC date")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--step", choices=["daily", "monthly"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--events", type=Path, help="Futures market_events.jsonl")
    parser.add_argument("--per-asset-usdt", type=float, help="Reset Spot inventory and Target at each start")
    args = parser.parse_args()
    spot = args.book == "spot"
    step = args.step or ("monthly" if spot else "daily")
    periods = list(windows(args.start, args.end, args.days, step))
    if args.output.exists() or args.workers < 1:
        parser.error("Choose a new output file and a positive worker count.")
    if spot:
        if args.events:
            parser.error("--events is only available for Futures.")
        scenario = load_spot_backtest_scenario(args.config, start_override=args.start.isoformat(),
                                               end_override=args.end.isoformat())
        if args.per_asset_usdt is None and not (scenario.starting_usdt or any(a.quantity for a in scenario.assets)):
            parser.error("Set Spot holdings or use --per-asset-usdt.")
        dataset = BinanceSpotHistoricalAdapter(scenario.data_cache_dir).load(scenario)
        replay = SpotReplay(scenario, dataset, args.per_asset_usdt)
    else:
        if not args.events or args.per_asset_usdt is not None:
            parser.error("Futures requires --events and uses the configured initial balance.")
        replay = FuturesReplay.load(args.config, args.events, args.start, args.end, Path("data/spot_backtest"))
    run(replay, periods, args.output, args.workers)


if __name__ == "__main__":
    main()
