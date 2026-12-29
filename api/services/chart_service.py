from __future__ import annotations

import csv
import math
import os
import re
from bisect import bisect_right
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from services.config_service import load_config
from services.history_service import load_balance_history, load_trade_history
from services.state_service import load_state, visible_futures_position
from core.runtime_db import list_strategy_chart_snapshots


CHART_DATASET_MAX_CANDLES = int(os.getenv("SCROOGE_CHART_DATASET_MAX_CANDLES", "10000"))
CHART_DATASET_PATH = os.getenv("SCROOGE_CHART_DATASET_PATH", "").strip()

_INTERVAL_TO_MS: dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
    "3d": 259_200_000,
    "1w": 604_800_000,
}
_PERIOD_UNIT_TO_MS = {
    "m": 60_000,
    "h": 3_600_000,
    "d": 86_400_000,
    "w": 604_800_000,
}
_PERIOD_RE = re.compile(r"^(?P<count>\d+)(?P<unit>[mhdwMHDW])$")
_INTERVAL_SEQUENCE: list[tuple[str, int]] = sorted(_INTERVAL_TO_MS.items(), key=lambda item: item[1])
STRATEGY_RSI_PERIOD = 11
STRATEGY_EMA_PERIOD = 50
STRATEGY_BB_PERIOD = 20
STRATEGY_BB_STD_MULT = 2.0
DEFAULT_STRATEGY_MEDIUM_INTERVAL = "1h"
DEFAULT_STRATEGY_BIG_INTERVAL = "4h"
DATASET_INDEX_STRIDE = 2048


@dataclass(frozen=True)
class _DatasetIndex:
    mtime_ns: int
    size: int
    fieldnames: tuple[str, ...]
    open_time_key: str
    samples: tuple[tuple[int, int], ...]
    last_ts_ms: int | None
    is_time_sorted: bool


_DATASET_INDEX_CACHE: dict[Path, _DatasetIndex] = {}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _to_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isfinite(number):
        return number
    return None


def _iso_from_ts_ms(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000, tz=UTC).isoformat()


def _parse_time_to_ms(value: Any) -> int | None:
    if value is None:
        return None

    if isinstance(value, (int, float)):
        raw = float(value)
        if raw > 10_000_000_000:  # milliseconds
            return int(raw)
        if raw > 100_000_000:  # seconds
            return int(raw * 1000)
        return None

    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None

        if raw.isdigit():
            numeric = int(raw)
            if numeric > 10_000_000_000:
                return numeric
            if numeric > 100_000_000:
                return numeric * 1000

        normalized = raw.replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(normalized)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return int(parsed.timestamp() * 1000)
        except ValueError:
            pass

        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                parsed = datetime.strptime(raw, fmt).replace(tzinfo=UTC)
                return int(parsed.timestamp() * 1000)
            except ValueError:
                continue

    return None


def _parse_interval_to_ms(interval: str) -> int:
    key = interval.strip()
    if key not in _INTERVAL_TO_MS:
        supported = ", ".join(sorted(_INTERVAL_TO_MS))
        raise ValueError(f"Unsupported interval: {interval}. Supported: {supported}")
    return _INTERVAL_TO_MS[key]


def _parse_period_to_ms(period: str) -> int:
    cleaned = period.strip()
    match = _PERIOD_RE.fullmatch(cleaned)
    if not match:
        raise ValueError("Invalid period format. Use values like 1d, 6h, 30m, 2w.")
    count = int(match.group("count"))
    if count < 1:
        raise ValueError("period count must be >= 1")
    unit = match.group("unit").lower()
    return count * _PERIOD_UNIT_TO_MS[unit]


def _resolve_chart_interval(period_ms: int, requested_interval: str, max_candles: int) -> str:
    requested_ms = _parse_interval_to_ms(requested_interval)
    max_candles = max(1, max_candles)
    min_interval_ms = math.ceil(period_ms / max_candles)

    if requested_ms >= min_interval_ms:
        return requested_interval

    resolved_interval = _INTERVAL_SEQUENCE[-1][0]
    for interval_name, interval_ms in _INTERVAL_SEQUENCE:
        if interval_ms >= min_interval_ms and interval_ms >= requested_ms:
            resolved_interval = interval_name
            break

    return resolved_interval


def _resolve_dataset_file_path() -> tuple[Path | None, list[str]]:
    warnings: list[str] = []
    candidates: list[Path] = []

    if CHART_DATASET_PATH:
        configured = Path(CHART_DATASET_PATH).expanduser()
        if configured.is_dir():
            candidates.extend(sorted(configured.glob("*.csv"), key=lambda path: path.stat().st_mtime, reverse=True))
            if not candidates:
                warnings.append(f"No CSV files found in dataset directory: {configured}")
        else:
            candidates.append(configured)

    default_runtime = Path("/runtime/chart_dataset.csv")
    default_local = _project_root() / "runtime" / "chart_dataset.csv"
    default_data_dir = _project_root() / "data"
    candidates.extend([default_runtime, default_local])
    if default_data_dir.exists():
        candidates.extend(sorted(default_data_dir.glob("*.csv"), key=lambda path: path.stat().st_mtime, reverse=True))

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve() if candidate.exists() else candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        if candidate.exists() and candidate.is_file():
            return candidate, warnings

    warnings.append("Local chart dataset unavailable: no CSV file was found.")
    return None, warnings


def _dataset_row_from_bytes(line: bytes, fieldnames: tuple[str, ...]) -> dict[str, str] | None:
    try:
        values = next(csv.reader([line.decode("utf-8")]))
    except (UnicodeDecodeError, csv.Error, StopIteration):
        return None
    return dict(zip(fieldnames, values))


def _dataset_time_from_bytes(
    line: bytes,
    *,
    fieldnames: tuple[str, ...],
    open_time_key: str,
) -> int | None:
    if fieldnames and fieldnames[0] == open_time_key:
        raw_time = line.split(b",", 1)[0].decode("utf-8", errors="ignore").strip().strip('"')
        return _parse_time_to_ms(raw_time)
    row = _dataset_row_from_bytes(line, fieldnames)
    return _parse_time_to_ms(row.get(open_time_key)) if row is not None else None


def _dataset_index(dataset_path: Path) -> tuple[_DatasetIndex | None, list[str]]:
    warnings: list[str] = []
    try:
        stat = dataset_path.stat()
    except OSError as exc:
        return None, [f"Failed to inspect dataset file {dataset_path}: {exc}"]

    cache_key = dataset_path.resolve()
    cached = _DATASET_INDEX_CACHE.get(cache_key)
    if cached is not None and cached.mtime_ns == stat.st_mtime_ns and cached.size == stat.st_size:
        return cached, warnings

    try:
        with dataset_path.open("rb") as file_obj:
            header_line = file_obj.readline()
            try:
                fieldnames = tuple(next(csv.reader([header_line.decode("utf-8-sig")])))
            except (UnicodeDecodeError, csv.Error, StopIteration):
                return None, [f"Dataset CSV has an invalid header: {dataset_path}"]
            open_time_key = next(
                (key for key in ("open_time", "time", "timestamp") if key in fieldnames),
                None,
            )
            if open_time_key is None:
                return None, [f"Dataset CSV missing time column (open_time/time/timestamp): {dataset_path}"]

            samples: list[tuple[int, int]] = []
            last_line: bytes | None = None
            row_index = 0
            while True:
                offset = file_obj.tell()
                line = file_obj.readline()
                if not line:
                    break
                if line.strip():
                    last_line = line
                if row_index % DATASET_INDEX_STRIDE == 0:
                    ts_ms = _dataset_time_from_bytes(
                        line,
                        fieldnames=fieldnames,
                        open_time_key=open_time_key,
                    )
                    if ts_ms is not None:
                        samples.append((ts_ms, offset))
                row_index += 1

            last_ts_ms = (
                _dataset_time_from_bytes(
                    last_line,
                    fieldnames=fieldnames,
                    open_time_key=open_time_key,
                )
                if last_line is not None
                else None
            )
    except OSError as exc:
        return None, [f"Failed to read dataset file {dataset_path}: {exc}"]

    sample_times = [sample[0] for sample in samples]
    is_time_sorted = all(left <= right for left, right in zip(sample_times, sample_times[1:]))
    if sample_times and last_ts_ms is not None and last_ts_ms < sample_times[-1]:
        is_time_sorted = False
    index = _DatasetIndex(
        mtime_ns=stat.st_mtime_ns,
        size=stat.st_size,
        fieldnames=fieldnames,
        open_time_key=open_time_key,
        samples=tuple(samples),
        last_ts_ms=last_ts_ms,
        is_time_sorted=is_time_sorted,
    )
    _DATASET_INDEX_CACHE.clear()
    _DATASET_INDEX_CACHE[cache_key] = index
    return index, warnings


def _read_dataset_rows(
    dataset_path: Path,
    symbol: str,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []

    index, index_warnings = _dataset_index(dataset_path)
    warnings.extend(index_warnings)
    if index is None:
        return [], warnings

    start_offset = 0
    if start_ms is not None and index.samples and index.is_time_sorted:
        sample_times = [sample[0] for sample in index.samples]
        sample_index = max(0, bisect_right(sample_times, start_ms) - 1)
        start_offset = index.samples[sample_index][1]

    try:
        with dataset_path.open("rb") as file_obj:
            file_obj.seek(start_offset)
            if start_offset == 0:
                file_obj.readline()
            symbol_key = "symbol" if "symbol" in index.fieldnames else None

            for line in file_obj:
                raw = _dataset_row_from_bytes(line, index.fieldnames)
                if raw is None:
                    continue
                ts_ms = _parse_time_to_ms(raw.get(index.open_time_key))
                if ts_ms is not None and start_ms is not None and ts_ms < start_ms:
                    continue
                if ts_ms is not None and end_ms is not None and ts_ms > end_ms and index.is_time_sorted:
                    break
                if symbol_key is not None:
                    csv_symbol = str(raw.get(symbol_key, "")).strip().upper()
                    if csv_symbol and csv_symbol != symbol:
                        continue

                open_price = _to_float(raw.get("open"))
                high_price = _to_float(raw.get("high"))
                low_price = _to_float(raw.get("low"))
                close_price = _to_float(raw.get("close"))
                volume = _to_float(raw.get("volume"))
                balance = _to_float(raw.get("balance"))
                ema = _to_float(raw.get("EMA") if "EMA" in raw else raw.get("ema"))
                rsi = _to_float(raw.get("RSI") if "RSI" in raw else raw.get("rsi"))
                bbl = _to_float(raw.get("BBL") if "BBL" in raw else raw.get("bbl"))
                bbm = _to_float(raw.get("BBM") if "BBM" in raw else raw.get("bbm"))
                bbu = _to_float(raw.get("BBU") if "BBU" in raw else raw.get("bbu"))
                atr = _to_float(raw.get("ATR") if "ATR" in raw else raw.get("atr"))
                if ts_ms is None or None in (open_price, high_price, low_price, close_price, volume):
                    continue
                rows.append(
                    {
                        "ts_ms": ts_ms,
                        "open": open_price,
                        "high": high_price,
                        "low": low_price,
                        "close": close_price,
                        "volume": volume,
                        "balance": balance,
                        "ema": ema,
                        "rsi": rsi,
                        "bbl": bbl,
                        "bbm": bbm,
                        "bbu": bbu,
                        "atr": atr,
                    }
                )
    except OSError as exc:
        warnings.append(f"Failed to read dataset file {dataset_path}: {exc}")
        return [], warnings

    if not rows:
        warnings.append(f"Dataset file has no valid OHLC rows: {dataset_path}")
        return [], warnings

    rows.sort(key=lambda row: int(row["ts_ms"]))
    deduped: list[dict[str, Any]] = []
    for row in rows:
        if deduped and int(deduped[-1]["ts_ms"]) == int(row["ts_ms"]):
            deduped[-1] = row
            continue
        deduped.append(row)

    indicator_keys = ("ema", "rsi", "bbl", "bbm", "bbu", "atr")
    has_indicator_values = any(
        _to_float(row.get(key)) is not None
        for row in deduped
        for key in indicator_keys
    )
    if has_indicator_values:
        trim_index = 0
        while trim_index < len(deduped):
            row = deduped[trim_index]
            if all(_to_float(row.get(key)) is not None for key in indicator_keys):
                break
            trim_index += 1
        if 0 < trim_index < len(deduped):
            deduped = deduped[trim_index:]

    return deduped, warnings


def _last_dataset_timestamp_for_symbol(
    dataset_path: Path,
    index: _DatasetIndex,
    symbol: str,
) -> int | None:
    if "symbol" not in index.fieldnames:
        return index.last_ts_ms

    offsets = [sample[1] for sample in index.samples]
    if not offsets:
        offsets = [0]
    try:
        with dataset_path.open("rb") as file_obj:
            for sample_index in range(len(offsets) - 1, -1, -1):
                start_offset = offsets[sample_index]
                end_offset = offsets[sample_index + 1] if sample_index + 1 < len(offsets) else index.size
                file_obj.seek(start_offset)
                if start_offset == 0:
                    file_obj.readline()
                latest: int | None = None
                while file_obj.tell() < end_offset:
                    line = file_obj.readline()
                    if not line:
                        break
                    raw = _dataset_row_from_bytes(line, index.fieldnames)
                    if raw is None or str(raw.get("symbol", "")).strip().upper() != symbol:
                        continue
                    ts_ms = _parse_time_to_ms(raw.get(index.open_time_key))
                    if ts_ms is not None:
                        latest = ts_ms
                if latest is not None:
                    return latest
    except OSError:
        return None
    return None


def _aggregate_rows(rows: list[dict[str, Any]], interval_ms: int) -> list[dict[str, Any]]:
    if not rows:
        return []

    aggregated: list[dict[str, Any]] = []
    bucket_start = (int(rows[0]["ts_ms"]) // interval_ms) * interval_ms
    current = {
        "ts_ms": bucket_start,
        "open": float(rows[0]["open"]),
        "high": float(rows[0]["high"]),
        "low": float(rows[0]["low"]),
        "close": float(rows[0]["close"]),
        "volume": float(rows[0]["volume"]),
        "balance": _to_float(rows[0].get("balance")),
        "ema": _to_float(rows[0].get("ema")),
        "rsi": _to_float(rows[0].get("rsi")),
        "bbl": _to_float(rows[0].get("bbl")),
        "bbm": _to_float(rows[0].get("bbm")),
        "bbu": _to_float(rows[0].get("bbu")),
        "atr": _to_float(rows[0].get("atr")),
    }

    for row in rows[1:]:
        ts_ms = int(row["ts_ms"])
        bucket = (ts_ms // interval_ms) * interval_ms
        if bucket != int(current["ts_ms"]):
            aggregated.append(current)
            current = {
                "ts_ms": bucket,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
                "balance": _to_float(row.get("balance")),
                "ema": _to_float(row.get("ema")),
                "rsi": _to_float(row.get("rsi")),
                "bbl": _to_float(row.get("bbl")),
                "bbm": _to_float(row.get("bbm")),
                "bbu": _to_float(row.get("bbu")),
                "atr": _to_float(row.get("atr")),
            }
            continue

        current["high"] = max(float(current["high"]), float(row["high"]))
        current["low"] = min(float(current["low"]), float(row["low"]))
        current["close"] = float(row["close"])
        current["volume"] = float(current["volume"]) + float(row["volume"])
        row_balance = _to_float(row.get("balance"))
        if row_balance is not None:
            current["balance"] = row_balance
        current["ema"] = _to_float(row.get("ema"))
        current["rsi"] = _to_float(row.get("rsi"))
        current["bbl"] = _to_float(row.get("bbl"))
        current["bbm"] = _to_float(row.get("bbm"))
        current["bbu"] = _to_float(row.get("bbu"))
        current["atr"] = _to_float(row.get("atr"))

    aggregated.append(current)
    return aggregated


def _rows_to_candles(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candles: list[dict[str, Any]] = []
    for row in rows:
        candle = {
            "time": _iso_from_ts_ms(int(row["ts_ms"])),
            "ts_ms": int(row["ts_ms"]),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
        }
        balance = _to_float(row.get("balance"))
        if balance is not None:
            candle["balance"] = balance
        candle["ema"] = _to_float(row.get("ema"))
        candle["rsi"] = _to_float(row.get("rsi"))
        candle["bbl"] = _to_float(row.get("bbl"))
        candle["bbm"] = _to_float(row.get("bbm"))
        candle["bbu"] = _to_float(row.get("bbu"))
        candle["atr"] = _to_float(row.get("atr"))
        candles.append(candle)
    return candles


def _fetch_candles_from_dataset(
    symbol: str,
    period_ms: int,
    interval: str,
    end_ms: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    dataset_path, path_warnings = _resolve_dataset_file_path()
    warnings.extend(path_warnings)
    if dataset_path is None:
        return [], warnings

    index, index_warnings = _dataset_index(dataset_path)
    warnings.extend(index_warnings)
    if index is None or index.last_ts_ms is None:
        return [], warnings

    interval_ms = _parse_interval_to_ms(interval)
    if index.is_time_sorted:
        dataset_end_ms = _last_dataset_timestamp_for_symbol(dataset_path, index, symbol)
        if dataset_end_ms is None:
            return [], warnings
        effective_end_ms = end_ms if end_ms is not None else dataset_end_ms
        effective_start_ms = max(0, effective_end_ms - period_ms)
        rows, row_warnings = _read_dataset_rows(
            dataset_path=dataset_path,
            symbol=symbol,
            start_ms=effective_start_ms,
            end_ms=effective_end_ms,
        )
    else:
        # Preserve support for legacy datasets that are not globally time ordered.
        rows, row_warnings = _read_dataset_rows(dataset_path=dataset_path, symbol=symbol)
        if not rows:
            warnings.extend(row_warnings)
            return [], warnings
        effective_end_ms = end_ms if end_ms is not None else int(rows[-1]["ts_ms"])
        effective_start_ms = max(0, effective_end_ms - period_ms)
    warnings.extend(row_warnings)
    if not rows:
        return [], warnings

    if interval_ms > _INTERVAL_TO_MS["1m"]:
        rows = _aggregate_rows(rows=rows, interval_ms=interval_ms)

    ranged = [row for row in rows if effective_start_ms <= int(row["ts_ms"]) <= effective_end_ms]

    if not ranged:
        warnings.append(
            "Dataset source has no candles in requested range. "
            f"File: {dataset_path}"
        )
        return [], warnings

    limit = max(1, CHART_DATASET_MAX_CANDLES)
    if len(ranged) > limit:
        ranged_count = len(ranged)
        step = math.ceil(len(ranged) / limit)
        sampled = ranged[::step]
        if sampled[-1]["ts_ms"] != ranged[-1]["ts_ms"]:
            sampled.append(ranged[-1])
        ranged = sampled
        warnings.append(
            f"Dataset candles downsampled from {ranged_count} to {len(ranged)} for performance "
            f"(SCROOGE_CHART_DATASET_MAX_CANDLES={CHART_DATASET_MAX_CANDLES})."
        )

    return _rows_to_candles(ranged), warnings


def _rsi(values: list[float], period: int) -> list[float | None]:
    output: list[float | None] = [None for _ in values]
    if period < 1 or len(values) <= period:
        return output

    gains = [0.0]
    losses = [0.0]
    for idx in range(1, len(values)):
        delta = values[idx] - values[idx - 1]
        gains.append(max(delta, 0.0))
        losses.append(abs(min(delta, 0.0)))

    avg_gain = sum(gains[1 : period + 1]) / period
    avg_loss = sum(losses[1 : period + 1]) / period

    def compute_rsi(gain: float, loss: float) -> float:
        if loss == 0:
            return 100.0
        rs = gain / loss
        return 100 - 100 / (1 + rs)

    output[period] = compute_rsi(avg_gain, avg_loss)
    for idx in range(period + 1, len(values)):
        avg_gain = ((avg_gain * (period - 1)) + gains[idx]) / period
        avg_loss = ((avg_loss * (period - 1)) + losses[idx]) / period
        output[idx] = compute_rsi(avg_gain, avg_loss)
    return output


def _points_from_series(times: list[str], values: list[float | None]) -> list[dict[str, Any]]:
    return [{"time": times[idx], "value": values[idx]} for idx in range(min(len(times), len(values)))]


def _normalize_strategy_interval(value: Any, default: str) -> str:
    raw = str(value or default).strip()
    if raw in _INTERVAL_TO_MS:
        return raw
    return default


def _build_indicator_spec(config: dict[str, Any]) -> dict[str, Any]:
    intervals = config.get("intervals")
    interval_map = intervals if isinstance(intervals, dict) else {}
    medium_interval = _normalize_strategy_interval(interval_map.get("medium"), DEFAULT_STRATEGY_MEDIUM_INTERVAL)
    big_interval = _normalize_strategy_interval(interval_map.get("big"), DEFAULT_STRATEGY_BIG_INTERVAL)
    return {
        "ema": {
            "period": STRATEGY_EMA_PERIOD,
            "interval": big_interval,
        },
        "rsi": {
            "period": STRATEGY_RSI_PERIOD,
            "interval": big_interval,
        },
        "bollinger": {
            "period": STRATEGY_BB_PERIOD,
            "std_mult": STRATEGY_BB_STD_MULT,
            "interval": medium_interval,
        },
    }


def _build_indicators_from_candle_fields(candles: list[dict[str, Any]]) -> dict[str, Any]:
    if not candles:
        return {}

    times = [str(candle["time"]) for candle in candles]
    ema_values = [_to_float(candle.get("ema")) for candle in candles]
    rsi_values = [_to_float(candle.get("rsi")) for candle in candles]
    bb_upper = [_to_float(candle.get("bbu")) for candle in candles]
    bb_middle = [_to_float(candle.get("bbm")) for candle in candles]
    bb_lower = [_to_float(candle.get("bbl")) for candle in candles]

    has_dataset_indicators = any(
        value is not None
        for series in (ema_values, rsi_values, bb_upper, bb_middle, bb_lower)
        for value in series
    )
    if not has_dataset_indicators:
        return {}

    return {
        "ema": _points_from_series(times, ema_values),
        "bollinger": {
            "upper": _points_from_series(times, bb_upper),
            "middle": _points_from_series(times, bb_middle),
            "lower": _points_from_series(times, bb_lower),
        },
        "rsi": _points_from_series(times, rsi_values),
    }


def _merge_indicator_history(history: dict[str, Any], recorded: dict[str, Any]) -> dict[str, Any]:
    if not recorded:
        return history
    if not history:
        return recorded

    def merge_series(previous: list[dict[str, Any]], decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not decisions:
            return previous
        first_decision_ms = _parse_time_to_ms(decisions[0]["time"])
        # Legacy values belong only before recorded decisions begin, never after.
        prefix = [
            point for point in previous
            if (ts_ms := _parse_time_to_ms(point["time"])) is not None and ts_ms < first_decision_ms
        ]
        return prefix + decisions

    return {
        "ema": merge_series(history.get("ema", []), recorded.get("ema", [])),
        "rsi": merge_series(history.get("rsi", []), recorded.get("rsi", [])),
        "bollinger": {
            band: merge_series(history.get("bollinger", {}).get(band, []), recorded.get("bollinger", {}).get(band, []))
            for band in ("upper", "middle", "lower")
        },
    }


def _build_recorded_strategy_indicators(
    symbol: str, start_ms: int, end_ms: int,
) -> tuple[dict[str, Any], list[str]]:
    rows = list_strategy_chart_snapshots(symbol, start_ms, end_ms)
    if not rows:
        return {}, []
    # Preserve entry decisions even when a wide chart window needs downsampling.
    step = max(1, math.ceil(len(rows) / max(1, CHART_DATASET_MAX_CANDLES)))
    selected = [row for index, row in enumerate(rows) if index % step == 0 or row["kind"] == "entry"]
    if selected[-1] is not rows[-1]:
        selected.append(rows[-1])
    warnings = []
    if rows[-1]["ts_ms"] < end_ms - 120_000:
        warnings.append("Strategy indicators have no recent decision samples in this window.")
    return _build_indicators_from_candle_fields(selected), warnings


def _normalize_open_position(position: Any) -> dict[str, Any] | None:
    if not isinstance(position, dict):
        return None

    entry = _to_float(position.get("entry"))
    sl = _to_float(position.get("sl"))
    tp = _to_float(position.get("tp"))
    trail_price = _to_float(position.get("trail_price"))
    liq_price = _to_float(position.get("liq_price"))
    size = _to_float(position.get("size"))
    time_ms = _parse_time_to_ms(position.get("time"))

    return {
        "side": position.get("side"),
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "trail_price": trail_price,
        "liq_price": liq_price,
        "size": size,
        "time": _iso_from_ts_ms(time_ms) if time_ms is not None else None,
        "trail_active": bool(position.get("trail_active", False)),
    }


def _build_current_levels(open_position: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not open_position:
        return []
    levels: list[dict[str, Any]] = []
    sl = _to_float(open_position.get("sl"))
    tp = _to_float(open_position.get("tp"))
    trail_price = _to_float(open_position.get("trail_price"))
    trail_active = bool(open_position.get("trail_active", False))
    if sl is not None:
        levels.append({"type": "sl", "price": sl})
    if trail_active:
        active_trail = trail_price if trail_price is not None else tp
        if active_trail is not None:
            levels.append({"type": "trail", "price": active_trail})
    elif tp is not None:
        levels.append({"type": "tp", "price": tp})
    return levels


def _build_rsi_levels(config: dict[str, Any]) -> dict[str, float | None]:
    params = config.get("params")
    params_map = params if isinstance(params, dict) else {}
    return {
        "long_tp": _to_float(params_map.get("rsi_long_tp_threshold")),
        "short_tp": _to_float(params_map.get("rsi_short_tp_threshold")),
    }


def _build_entry_rule_spec(config: dict[str, Any]) -> dict[str, Any]:
    params = config.get("params")
    params_map = params if isinstance(params, dict) else {}
    return {
        "long": {
            "rsi_open_threshold": _to_float(params_map.get("rsi_long_open_threshold")),
        },
        "short": {
            "rsi_open_threshold": _to_float(params_map.get("rsi_short_open_threshold")),
        },
    }


def _build_markers(state: dict[str, Any], range_start_ms: int | None, range_end_ms: int | None) -> dict[str, list[dict[str, Any]]]:
    markers = {
        "entries": [],
        "exits": [],
        "stop_loss": [],
        "take_profit": [],
        "liquidation": [],
    }

    history = state.get("trade_history")
    if not isinstance(history, list):
        return markers

    for item in history:
        if not isinstance(item, dict):
            continue

        entry_time_ms = _parse_time_to_ms(item.get("entry_time")) or _parse_time_to_ms(item.get("time"))
        exit_time_ms = _parse_time_to_ms(item.get("exit_time")) or entry_time_ms

        def in_range(ts_ms: int | None) -> bool:
            if ts_ms is None:
                return False
            if range_start_ms is not None and ts_ms < range_start_ms:
                return False
            if range_end_ms is not None and ts_ms > range_end_ms:
                return False
            return True

        side = str(item.get("side", "")).lower()
        entry_price = _to_float(item.get("entry"))
        exit_price = _to_float(item.get("exit"))
        reason = str(item.get("exit_reason", "")).lower()

        if entry_price is not None and in_range(entry_time_ms):
            markers["entries"].append(
                {
                    "time": _iso_from_ts_ms(entry_time_ms),
                    "price": entry_price,
                    **({"entry_market":item["entry_market"]} if item.get("entry_market") else {}),
                    "side": side,
                }
            )

        if exit_price is not None and in_range(exit_time_ms):
            exit_marker = {
                "time": _iso_from_ts_ms(exit_time_ms),
                "price": exit_price,
                "side": side,
                "reason": reason,
                "net_pnl": _to_float(item.get("net_pnl")),
            }
            markers["exits"].append(exit_marker)
            if reason == "stop_loss":
                markers["stop_loss"].append(exit_marker)
            elif reason == "take_profit":
                markers["take_profit"].append(exit_marker)
            elif reason == "liquidation":
                markers["liquidation"].append(exit_marker)

    return markers


def _build_equity_curve_from_candle_balance(candles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    for candle in candles:
        balance = _to_float(candle.get("balance"))
        time_value = candle.get("time")
        if balance is None or time_value is None:
            continue
        points.append({"time": str(time_value), "balance": balance})
    return points


def _build_equity_curve_from_balance_history(state: dict[str, Any], candles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    history = state.get("balance_history")
    if not isinstance(history, list):
        return []

    balances: list[float] = []
    for item in history:
        value = _to_float(item)
        if value is not None:
            balances.append(value)

    if not balances:
        return []

    candle_times = [str(candle.get("time")) for candle in candles if candle.get("time")]
    points: list[dict[str, Any]] = []

    if len(candle_times) >= len(balances):
        x_values = candle_times[-len(balances) :]
    else:
        x_values = [str(idx + 1) for idx in range(len(balances))]

    for idx, balance in enumerate(balances):
        points.append({"time": x_values[idx], "balance": balance})
    return points


def _resolve_initial_balance(state: dict[str, Any], config: dict[str, Any]) -> float | None:
    balance_history = state.get("balance_history")
    if isinstance(balance_history, list) and balance_history:
        first_balance = _to_float(balance_history[0])
        if first_balance is not None:
            return first_balance

    configured = _to_float(config.get("initial_balance"))
    if configured is not None:
        return configured

    current = _to_float(state.get("balance"))
    if current is not None:
        return current

    return None


def _build_equity_curve(
    state: dict[str, Any],
    candles: list[dict[str, Any]],
    config: dict[str, Any],
    range_start_ms: int | None,
    range_end_ms: int | None,
) -> list[dict[str, Any]]:
    history = state.get("trade_history")
    if not isinstance(history, list) or not history:
        return _build_equity_curve_from_balance_history(state=state, candles=candles)

    initial_balance = _resolve_initial_balance(state=state, config=config)
    if initial_balance is None:
        return _build_equity_curve_from_balance_history(state=state, candles=candles)

    trade_points: list[tuple[int, float]] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        ts_ms = _parse_time_to_ms(item.get("exit_time")) or _parse_time_to_ms(item.get("time"))
        pnl = _to_float(item.get("net_pnl"))
        if ts_ms is None or pnl is None:
            continue
        trade_points.append((ts_ms, pnl))

    if not trade_points:
        return _build_equity_curve_from_balance_history(state=state, candles=candles)

    trade_points.sort(key=lambda point: point[0])
    current_balance = float(initial_balance)
    points: list[dict[str, Any]] = []

    if range_start_ms is not None:
        for ts_ms, pnl in trade_points:
            if ts_ms < range_start_ms:
                current_balance += pnl
                continue
            break
        points.append({"time": _iso_from_ts_ms(range_start_ms), "balance": current_balance})

    for ts_ms, pnl in trade_points:
        if range_start_ms is not None and ts_ms < range_start_ms:
            continue
        if range_end_ms is not None and ts_ms > range_end_ms:
            break
        # Keep a pre-event point at the same timestamp so UI can render step-like jumps.
        if points:
            points.append({"time": _iso_from_ts_ms(ts_ms), "balance": current_balance})
        current_balance += pnl
        points.append({"time": _iso_from_ts_ms(ts_ms), "balance": current_balance})

    if range_end_ms is not None:
        has_range_end = bool(points and points[-1]["time"] == _iso_from_ts_ms(range_end_ms))
        if not has_range_end:
            points.append({"time": _iso_from_ts_ms(range_end_ms), "balance": current_balance})

    return points


def _estimate_price_for_rsi_threshold(
    reference_closes: list[float],
    *,
    period: int,
    threshold: float,
) -> float | None:
    if len(reference_closes) < period + 1:
        return None

    recent_window = reference_closes[-max(period + 4, 16) :]
    base_low = min(recent_window)
    base_high = max(recent_window)
    if not math.isfinite(base_low) or not math.isfinite(base_high) or base_high <= 0:
        return None

    low = max(base_low * 0.85, 1e-8)
    high = max(base_high * 1.15, low * 1.05)

    def rsi_for(candidate_close: float) -> float | None:
        if candidate_close <= 0 or not math.isfinite(candidate_close):
            return None
        rsi_values = _rsi(reference_closes + [candidate_close], period=period)
        rsi_value = rsi_values[-1] if rsi_values else None
        return _to_float(rsi_value)

    low_rsi = rsi_for(low)
    high_rsi = rsi_for(high)

    expansion_steps = 0
    while (low_rsi is None or low_rsi > threshold) and expansion_steps < 24:
        low *= 0.95
        low_rsi = rsi_for(low)
        expansion_steps += 1

    expansion_steps = 0
    while (high_rsi is None or high_rsi < threshold) and expansion_steps < 24:
        high *= 1.05
        high_rsi = rsi_for(high)
        expansion_steps += 1

    if low_rsi is None or high_rsi is None or low_rsi > threshold or high_rsi < threshold:
        return None

    for _ in range(36):
        mid = (low + high) / 2.0
        mid_rsi = rsi_for(mid)
        if mid_rsi is None:
            return None
        if mid_rsi < threshold:
            low = mid
        else:
            high = mid

    estimate = (low + high) / 2.0
    return estimate if math.isfinite(estimate) and estimate > 0 else None


def estimate_extreme_rsi_price(
    *,
    symbol: str | None,
    side: str | None,
    config: dict[str, Any],
) -> dict[str, Any] | None:
    normalized_symbol = str(symbol or "").strip().upper()
    normalized_side = str(side or "").strip().lower()
    if not normalized_symbol or normalized_side not in {"long", "short"}:
        return None

    params = config.get("params")
    params_map = params if isinstance(params, dict) else {}
    threshold_key = "rsi_extreme_long" if normalized_side == "long" else "rsi_extreme_short"
    threshold = _to_float(params_map.get(threshold_key))
    if threshold is None:
        return None

    indicator_spec = _build_indicator_spec(config)
    rsi_spec = indicator_spec.get("rsi") if isinstance(indicator_spec, dict) else None
    if not isinstance(rsi_spec, dict):
        return None

    interval = str(rsi_spec.get("interval") or DEFAULT_STRATEGY_BIG_INTERVAL).strip()
    period = int(rsi_spec.get("period") or STRATEGY_RSI_PERIOD)
    try:
        interval_ms = _parse_interval_to_ms(interval)
    except ValueError:
        return None

    period_ms = interval_ms * max(period + 18, 40)
    candles, _warnings = _fetch_candles_from_dataset(
        symbol=normalized_symbol,
        period_ms=period_ms,
        interval=interval,
        end_ms=None,
    )
    if len(candles) < period + 2:
        return None

    closes = [float(candle["close"]) for candle in candles if _to_float(candle.get("close")) is not None]
    if len(closes) < period + 2:
        return None

    current_close = closes[-1]
    reference_closes = closes[:-1]
    estimate_price = _estimate_price_for_rsi_threshold(reference_closes, period=period, threshold=threshold)
    if estimate_price is None:
        return None

    current_rsi_values = _rsi(reference_closes + [current_close], period=period)
    current_rsi = _to_float(current_rsi_values[-1] if current_rsi_values else None)

    return {
        "threshold": threshold,
        "price_estimate": estimate_price,
        "interval": interval,
        "current_rsi": current_rsi,
    }


def build_chart_payload(
    symbol: str | None,
    period: str,
    interval: str,
    include_indicators: bool = True,
    end: str | None = None,
) -> dict[str, Any]:
    warnings: list[str] = []
    config: dict[str, Any] = {}
    state: dict[str, Any] = {}

    try:
        config = load_config()
    except Exception as exc:  # noqa: BLE001
        warnings.append(str(exc))

    try:
        loaded_state, state_warnings = load_state()
        state = loaded_state
        warnings.extend(state_warnings)
    except Exception as exc:  # noqa: BLE001
        warnings.append(str(exc))
        state = {
            "position": None,
            "balance": None,
        }

    trade_history, trade_history_warnings = load_trade_history()
    balance_history, balance_history_warnings = load_balance_history()
    warnings.extend(trade_history_warnings)
    warnings.extend(balance_history_warnings)

    state_for_chart = dict(state)
    state_for_chart["trade_history"] = trade_history
    state_for_chart["balance_history"] = balance_history
    if state_for_chart.get("balance") is None and balance_history:
        state_for_chart["balance"] = balance_history[-1]

    resolved_symbol = (symbol or str(config.get("symbol", "BTCUSDT"))).strip().upper()
    if not resolved_symbol:
        resolved_symbol = "BTCUSDT"

    period_ms = _parse_period_to_ms(period)
    interval_used = _resolve_chart_interval(
        period_ms=period_ms,
        requested_interval=interval,
        max_candles=CHART_DATASET_MAX_CANDLES,
    )

    end_ms = None
    if end:
        end_ms = _parse_time_to_ms(end)
        if end_ms is None:
            raise ValueError("Invalid end format. Use ISO datetime or unix timestamp.")

    candles, candle_warnings = _fetch_candles_from_dataset(
        symbol=resolved_symbol,
        period_ms=period_ms,
        interval=interval_used,
        end_ms=end_ms,
    )
    warnings.extend(candle_warnings)

    range_start_ms = candles[0]["ts_ms"] if candles else None
    range_end_ms = candles[-1]["ts_ms"] if candles else None
    if end_ms is None and range_end_ms is not None:
        stale_after_ms = max(3 * _parse_interval_to_ms(interval_used), 5 * _INTERVAL_TO_MS["1m"])
        if int(datetime.now(UTC).timestamp() * 1000) - range_end_ms > stale_after_ms:
            warnings.append("Local chart candles are stale. Showing the latest recorded candles.")

    open_position = _normalize_open_position(visible_futures_position(state_for_chart.get("position"), state_for_chart))
    current_levels = _build_current_levels(open_position)
    rsi_levels = _build_rsi_levels(config)
    entry_rule_spec = _build_entry_rule_spec(config)
    indicator_spec = _build_indicator_spec(config)
    indicators: dict[str, Any] = {}
    indicator_source: str | None = None
    if include_indicators and candles:
        decision_end_ms = end_ms if end_ms is not None else min(
            int(datetime.now(UTC).timestamp() * 1000),
            range_end_ms + 2 * _parse_interval_to_ms(interval_used),
        )
        try:
            indicators, decision_warnings = _build_recorded_strategy_indicators(
                resolved_symbol, range_start_ms, decision_end_ms,
            )
            warnings.extend(decision_warnings)
        except OSError as exc:
            warnings.append(f"Recorded strategy indicators unavailable: {exc}")
        if indicators:
            indicator_source = "strategy_decisions"
            latest_decision_ms = _parse_time_to_ms(indicators["ema"][-1]["time"])
            if latest_decision_ms is not None:
                range_end_ms = max(range_end_ms, latest_decision_ms)

    if include_indicators and candles:
        recorded_indicators = indicators
        historical_indicators = _build_indicators_from_candle_fields(candles)
        indicators = _merge_indicator_history(historical_indicators, recorded_indicators)
        if recorded_indicators:
            if indicators != recorded_indicators:
                indicator_source = "dataset+strategy_decisions"
        elif indicators:
            indicator_source = "dataset"
        else:
            warnings.append("No recorded strategy indicators in this window. Indicator lines are unavailable.")
    markers = _build_markers(state=state_for_chart, range_start_ms=range_start_ms, range_end_ms=range_end_ms) if candles else {
        "entries": [], "exits": [], "stop_loss": [], "take_profit": [], "liquidation": [],
    }
    equity_curve = _build_equity_curve_from_candle_balance(candles)
    if not equity_curve:
        equity_curve = _build_equity_curve(
            state=state_for_chart,
            candles=candles,
            config=config,
            range_start_ms=range_start_ms,
            range_end_ms=range_end_ms,
        )

    # Remove internal timestamp helper before returning response.
    public_candles = [{k: v for k, v in candle.items() if k != "ts_ms"} for candle in candles]

    return {
        "symbol": resolved_symbol,
        "interval": interval_used,
        "requested_interval": interval,
        "source": "dataset",
        "period": period,
        "candles": public_candles,
        "markers": markers,
        "current_levels": current_levels,
        "rsi_levels": rsi_levels,
        "entry_rule_spec": entry_rule_spec,
        "indicator_spec": indicator_spec,
        "indicator_source": indicator_source,
        "open_position": open_position,
        "indicators": indicators,
        "equity_curve": equity_curve,
        "range_start": _iso_from_ts_ms(range_start_ms) if range_start_ms is not None else None,
        "range_end": _iso_from_ts_ms(range_end_ms) if range_end_ms is not None else None,
        "warnings": warnings,
    }
