from __future__ import annotations

import argparse
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass, replace
from datetime import UTC, datetime
import json
from itertools import product
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any

from tqdm import tqdm
import yaml

from backtest.spot_engine import SpotPortfolioBacktester
from backtest.spot_market_data import BinanceSpotHistoricalAdapter, SpotHistoricalDataset
from backtest.spot_reporting import write_spot_backtest_artifacts
from backtest.spot_runner import SpotMarketDataProgressBars, SpotReplayProgress
from backtest.spot_scenario import (
    SpotBacktestScenario,
    load_spot_backtest_scenario,
    scenario_as_dict,
)
from core.spot_signal import SpotSignalConfig
from core.spot_waiter_cleanup import AgingCleanupRule


@dataclass(frozen=True)
class SpotSweepVariant:
    name: str
    levels_pct: tuple[float, ...]
    accumulation_levels_pct: tuple[float, ...]
    accumulate_asset_pct: float | None
    minimum_holding_pct: float | None
    close_profit_pct: float
    free_cash_retention_pct: float
    unrealized_pnl_pct: float
    deep_loss_enabled: bool
    deep_loss_min_age_days: float
    deep_loss_required_reverse_level: int
    max_open_bargains_per_asset: int | None
    aging_cleanup_enabled: bool
    age_l3_min_age_days: float
    age_l2_min_age_days: float
    age_l1_min_age_days: float
    capacity_cleanup_min_age_days: float
    capacity_cleanup_required_reverse_level: int
    capacity_cleanup_enabled: bool


@dataclass(frozen=True)
class SpotSweepConfig:
    name: str
    config_path: Path
    base_config_path: Path
    output_dir: Path
    scenario: SpotBacktestScenario
    variants: tuple[SpotSweepVariant, ...]
    objective_asset_order: tuple[str, ...]
    market_data_workers: int = 3
    replay_parallel: bool = True
    replay_max_workers: int = 2
    resume: bool = True
    continue_on_error: bool = True
    artifact_mode: str = "full"


_SWEEP_WORKER_CONFIG: SpotSweepConfig | None = None
_SWEEP_WORKER_DATASET: SpotHistoricalDataset | None = None


def _format_level(value: float | int | None) -> str:
    if value is None:
        return "none"
    return f"{value:g}".replace("-", "neg").replace(".", "p")


def _variant_name(levels_pct: tuple[float, ...]) -> str:
    return "-".join(_format_level(value) for value in levels_pct)


def _parameter_variant_name(
    *,
    close_profit_pct: float,
    free_cash_retention_pct: float,
    unrealized_pnl_pct: float,
) -> str:
    return (
        f"tp-{_format_level(close_profit_pct)}"
        f"-ret-{_format_level(free_cash_retention_pct)}"
        f"-loss-{_format_level(unrealized_pnl_pct)}"
    )


def _required_mapping(value: Any, *, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a YAML object.")
    return value


def load_spot_sweep_config(
    path: str | Path,
    *,
    output_override: str | Path | None = None,
) -> SpotSweepConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as file_obj:
        root = yaml.safe_load(file_obj)
    root = _required_mapping(root, field_name="Spot sweep config")
    payload = _required_mapping(root.get("spot_sweep"), field_name="spot_sweep")

    base_config_raw = str(payload.get("base_config") or "").strip()
    if not base_config_raw:
        raise ValueError("spot_sweep.base_config is required.")
    base_config_path = Path(base_config_raw).expanduser()
    if not base_config_path.is_absolute():
        base_config_path = (config_path.parent / base_config_path).resolve()

    output_raw = output_override or payload.get("output_dir")
    if not output_raw:
        raise ValueError("spot_sweep.output_dir is required.")
    output_dir = Path(str(output_raw)).expanduser()
    if not output_dir.is_absolute():
        output_dir = (config_path.parent / output_dir).resolve()

    artifact_mode = str(payload.get("artifact_mode") or "full").strip().lower()
    if artifact_mode not in {"full", "compact"}:
        raise ValueError("spot_sweep.artifact_mode must be 'full' or 'compact'.")

    start = str(payload["start"]) if payload.get("start") is not None else None
    end = str(payload["end"]) if payload.get("end") is not None else None
    scenario = load_spot_backtest_scenario(
        base_config_path,
        start_override=start,
        end_override=end,
    )

    variants: list[SpotSweepVariant] = []
    raw_named_variants = payload.get("variants")
    raw_levels_variants = payload.get("levels_pct")
    raw_accumulation_levels_variants = payload.get("accumulation_levels_pct")
    parameter_grid_raw = payload.get("parameter_grid")
    if parameter_grid_raw is None:
        if (
            raw_named_variants is None
            and raw_levels_variants is None
            and raw_accumulation_levels_variants is None
        ):
            raise ValueError(
                "spot_sweep must contain levels_pct or accumulation_levels_pct combinations."
            )
        parameter_grid: dict[str, Any] = {}
    else:
        parameter_grid = _required_mapping(
            parameter_grid_raw,
            field_name="spot_sweep.parameter_grid",
        )
        supported = {
            "levels_pct",
            "accumulation_levels_pct",
            "accumulate_asset_pct",
            "minimum_holding_pct",
            "close_profit_pct",
            "free_cash_retention_pct",
            "unrealized_pnl_pct",
            "deep_loss_enabled",
            "deep_loss_min_age_days",
            "deep_loss_required_reverse_level",
            "max_open_bargains_per_asset",
            "aging_cleanup_enabled",
            "age_l3_min_age_days",
            "age_l2_min_age_days",
            "age_l1_min_age_days",
            "capacity_cleanup_min_age_days",
            "capacity_cleanup_required_reverse_level",
            "capacity_cleanup_enabled",
        }
        unknown = sorted(set(parameter_grid) - supported)
        if unknown:
            raise ValueError(f"Unsupported Spot sweep parameters: {', '.join(unknown)}.")
        if raw_levels_variants is None and parameter_grid.get("levels_pct") is not None:
            raw_levels_variants = parameter_grid["levels_pct"]
        if (
            raw_accumulation_levels_variants is None
            and parameter_grid.get("accumulation_levels_pct") is not None
        ):
            raw_accumulation_levels_variants = parameter_grid["accumulation_levels_pct"]

    level_options: list[tuple[float, ...]] = []
    if raw_levels_variants is None:
        level_options.append(tuple(scenario.signal.levels_pct))
    else:
        if not isinstance(raw_levels_variants, list) or not raw_levels_variants:
            raise ValueError("spot_sweep.levels_pct must contain at least one level combination.")
        for index, raw_levels in enumerate(raw_levels_variants):
            if not isinstance(raw_levels, list):
                raise ValueError(f"spot_sweep.levels_pct[{index}] must be a list.")
            levels = tuple(float(value) for value in raw_levels)
            SpotSignalConfig(
                levels_pct=levels,
                base_tranches_pct=scenario.signal.base_tranches_pct,
                accumulation_tranches_pct=scenario.signal.accumulation_tranches_pct,
            )
            level_options.append(levels)

    accumulation_level_options: list[tuple[float, ...]] = []
    if raw_accumulation_levels_variants is None:
        accumulation_level_options.append(tuple(scenario.signal.accumulation_levels_pct))
    else:
        if (
            not isinstance(raw_accumulation_levels_variants, list)
            or not raw_accumulation_levels_variants
        ):
            raise ValueError(
                "spot_sweep.accumulation_levels_pct must contain at least one level combination."
            )
        for index, raw_levels in enumerate(raw_accumulation_levels_variants):
            if not isinstance(raw_levels, list):
                raise ValueError(
                    f"spot_sweep.accumulation_levels_pct[{index}] must be a list."
                )
            accumulation_levels = tuple(float(value) for value in raw_levels)
            SpotSignalConfig(
                levels_pct=scenario.signal.levels_pct,
                base_tranches_pct=scenario.signal.base_tranches_pct,
                accumulation_levels_pct=accumulation_levels,
                accumulation_tranches_pct=scenario.signal.accumulation_tranches_pct,
            )
            accumulation_level_options.append(accumulation_levels)

    def grid_values(key: str, baseline: float) -> list[float]:
        raw_values = parameter_grid.get(key)
        if raw_values is None:
            return [baseline]
        if not isinstance(raw_values, list) or not raw_values:
            raise ValueError(f"spot_sweep.parameter_grid.{key} must be a non-empty list.")
        return [float(value) for value in raw_values]

    def boolean_grid_values(key: str, baseline: bool) -> list[bool]:
        raw_values = parameter_grid.get(key)
        if raw_values is None:
            return [baseline]
        if not isinstance(raw_values, list) or not raw_values:
            raise ValueError(f"spot_sweep.parameter_grid.{key} must be a non-empty list.")
        if any(not isinstance(value, bool) for value in raw_values):
            raise ValueError(f"spot_sweep.parameter_grid.{key} must contain booleans.")
        return list(raw_values)

    def cap_grid_values() -> list[int | None]:
        raw_values = parameter_grid.get("max_open_bargains_per_asset")
        if raw_values is None:
            return [scenario.waiter_cleanup.max_open_bargains_per_asset]
        if not isinstance(raw_values, list) or not raw_values:
            raise ValueError(
                "spot_sweep.parameter_grid.max_open_bargains_per_asset must be a non-empty list."
            )
        values: list[int | None] = []
        for value in raw_values:
            if value is None:
                values.append(None)
                continue
            parsed = int(value)
            if parsed != value:
                raise ValueError("max_open_bargains_per_asset must contain integers or null.")
            values.append(parsed)
        return values

    close_profit_options = grid_values(
        "close_profit_pct",
        scenario.progression.close_profit_pct,
    )
    minimum_holding_options: list[float | None] = [None]
    if "minimum_holding_pct" in parameter_grid:
        minimum_holding_options = grid_values("minimum_holding_pct", 0.0)
    accumulate_asset_options: list[float | None] = [None]
    if "accumulate_asset_pct" in parameter_grid:
        accumulate_asset_options = grid_values("accumulate_asset_pct", 0.0)
    retention_options = grid_values(
        "free_cash_retention_pct",
        scenario.free_cash_retention_pct,
    )
    unrealized_pnl_options = grid_values(
        "unrealized_pnl_pct",
        scenario.waiter_cleanup.deep_loss_unrealized_pnl_pct,
    )
    deep_loss_enabled_options = boolean_grid_values(
        "deep_loss_enabled", scenario.waiter_cleanup.deep_loss_enabled
    )
    aging_by_level = {
        item.required_reverse_level: item.min_age_days
        for item in scenario.waiter_cleanup.aging_rules
    }
    deep_loss_age_options = grid_values(
        "deep_loss_min_age_days",
        scenario.waiter_cleanup.deep_loss_min_age_days,
    )
    deep_loss_level_options = grid_values(
        "deep_loss_required_reverse_level",
        scenario.waiter_cleanup.deep_loss_required_reverse_level,
    )
    max_open_options = cap_grid_values()
    aging_cleanup_enabled_options = boolean_grid_values(
        "aging_cleanup_enabled", scenario.waiter_cleanup.aging_cleanup_enabled
    )
    age_l3_options = grid_values("age_l3_min_age_days", aging_by_level.get(3, 30))
    age_l2_options = grid_values("age_l2_min_age_days", aging_by_level.get(2, 60))
    age_l1_options = grid_values("age_l1_min_age_days", aging_by_level.get(1, 90))
    capacity_age_options = grid_values(
        "capacity_cleanup_min_age_days",
        scenario.waiter_cleanup.capacity_cleanup_min_age_days,
    )
    capacity_level_options = grid_values(
        "capacity_cleanup_required_reverse_level",
        scenario.waiter_cleanup.capacity_cleanup_required_reverse_level,
    )
    capacity_cleanup_enabled_options = boolean_grid_values(
        "capacity_cleanup_enabled", scenario.waiter_cleanup.capacity_cleanup_enabled
    )
    seen: set[tuple[Any, ...]] = set()
    parameter_sweep = parameter_grid_raw is not None
    for (
        levels,
        accumulation_levels,
        accumulate_asset_pct,
        minimum_holding_pct,
        close_profit,
        retention,
        unrealized_pnl,
        deep_loss_enabled,
        deep_loss_age,
        deep_loss_level_raw,
        max_open_raw,
        aging_cleanup_enabled,
        age_l3,
        age_l2,
        age_l1,
        capacity_age,
        capacity_level_raw,
        capacity_cleanup_enabled,
    ) in product(
        level_options,
        accumulation_level_options,
        accumulate_asset_options,
        minimum_holding_options,
        close_profit_options,
        retention_options,
        unrealized_pnl_options,
        deep_loss_enabled_options,
        deep_loss_age_options,
        deep_loss_level_options,
        max_open_options,
        aging_cleanup_enabled_options,
        age_l3_options,
        age_l2_options,
        age_l1_options,
        capacity_age_options,
        capacity_level_options,
        capacity_cleanup_enabled_options,
    ):
        if accumulate_asset_pct is not None and not 0 <= accumulate_asset_pct <= 100:
            raise ValueError("accumulate_asset_pct must be in the range [0, 100].")
        if minimum_holding_pct is not None and not 0 <= minimum_holding_pct <= 100:
            raise ValueError("minimum_holding_pct must be in the range [0, 100].")
        deep_loss_level = int(deep_loss_level_raw)
        capacity_level = int(capacity_level_raw)
        max_open = None if max_open_raw is None else int(max_open_raw)
        if deep_loss_level != deep_loss_level_raw:
            raise ValueError("deep_loss_required_reverse_level must contain integers.")
        if max_open_raw is not None and max_open != max_open_raw:
            raise ValueError("max_open_bargains_per_asset must contain integers.")
        if capacity_level != capacity_level_raw:
            raise ValueError("capacity_cleanup_required_reverse_level must contain integers.")
        replace(scenario.progression, close_profit_pct=close_profit)
        replace(
            scenario.waiter_cleanup,
            deep_loss_unrealized_pnl_pct=unrealized_pnl,
            deep_loss_enabled=deep_loss_enabled,
            deep_loss_min_age_days=deep_loss_age,
            deep_loss_required_reverse_level=deep_loss_level,
            max_open_bargains_per_asset=max_open,
            aging_cleanup_enabled=aging_cleanup_enabled,
            aging_rules=(
                AgingCleanupRule(min_age_days=age_l3, required_reverse_level=3),
                AgingCleanupRule(min_age_days=age_l2, required_reverse_level=2),
                AgingCleanupRule(min_age_days=age_l1, required_reverse_level=1),
            ),
            capacity_cleanup_min_age_days=capacity_age,
            capacity_cleanup_required_reverse_level=capacity_level,
            capacity_cleanup_enabled=capacity_cleanup_enabled,
        )
        if not 0 <= retention <= 100:
            raise ValueError("Spot free cash retention must be in the range [0, 100].")
        key = (
            levels,
            accumulation_levels,
            accumulate_asset_pct,
            minimum_holding_pct,
            close_profit,
            retention,
            unrealized_pnl,
            deep_loss_enabled,
            deep_loss_age,
            deep_loss_level,
            max_open,
            aging_cleanup_enabled,
            age_l3,
            age_l2,
            age_l1,
            capacity_age,
            capacity_level,
            capacity_cleanup_enabled,
        )
        if key in seen:
            raise ValueError(f"Duplicate Spot sweep combination: {key}.")
        seen.add(key)
        parameter_name = _parameter_variant_name(
            close_profit_pct=close_profit,
            free_cash_retention_pct=retention,
            unrealized_pnl_pct=unrealized_pnl,
        )
        optional_name_parts = []
        optional_values = (
            ("accumulate_asset_pct", "asset", accumulate_asset_pct),
            ("minimum_holding_pct", "hold", minimum_holding_pct),
            ("deep_loss_enabled", "loss", int(deep_loss_enabled)),
            ("deep_loss_min_age_days", "lossage", deep_loss_age),
            ("deep_loss_required_reverse_level", "losslevel", deep_loss_level),
            ("max_open_bargains_per_asset", "maxopen", max_open),
            ("aging_cleanup_enabled", "aging", int(aging_cleanup_enabled)),
            ("age_l3_min_age_days", "l3age", age_l3),
            ("age_l2_min_age_days", "l2age", age_l2),
            ("age_l1_min_age_days", "l1age", age_l1),
            ("capacity_cleanup_min_age_days", "capage", capacity_age),
            ("capacity_cleanup_required_reverse_level", "caplevel", capacity_level),
            ("capacity_cleanup_enabled", "cap", int(capacity_cleanup_enabled)),
        )
        for key_name, label, value in optional_values:
            if key_name in parameter_grid:
                optional_name_parts.append(f"{label}-{_format_level(value)}")
        if optional_name_parts:
            parameter_name = f"{parameter_name}-{'-'.join(optional_name_parts)}"
        accumulation_name = f"acc-{'-'.join(_format_level(value) for value in accumulation_levels)}"
        if parameter_sweep:
            name_parts = []
            if len(level_options) > 1:
                name_parts.append(_variant_name(levels))
            if len(accumulation_level_options) > 1:
                name_parts.append(accumulation_name)
            name_parts.append(parameter_name)
            name = "-".join(name_parts)
        else:
            name = _variant_name(levels)
            if len(accumulation_level_options) > 1:
                name = f"{name}-{accumulation_name}"
        variants.append(
            SpotSweepVariant(
                name=name,
                levels_pct=levels,
                accumulation_levels_pct=accumulation_levels,
                accumulate_asset_pct=accumulate_asset_pct,
                minimum_holding_pct=minimum_holding_pct,
                close_profit_pct=close_profit,
                free_cash_retention_pct=retention,
                unrealized_pnl_pct=unrealized_pnl,
                deep_loss_enabled=deep_loss_enabled,
                deep_loss_min_age_days=deep_loss_age,
                deep_loss_required_reverse_level=deep_loss_level,
                max_open_bargains_per_asset=max_open,
                aging_cleanup_enabled=aging_cleanup_enabled,
                age_l3_min_age_days=age_l3,
                age_l2_min_age_days=age_l2,
                age_l1_min_age_days=age_l1,
                capacity_cleanup_min_age_days=capacity_age,
                capacity_cleanup_required_reverse_level=capacity_level,
                capacity_cleanup_enabled=capacity_cleanup_enabled,
            )
        )

    if raw_named_variants is not None:
        if not isinstance(raw_named_variants, list) or not raw_named_variants:
            raise ValueError("spot_sweep.variants must be a non-empty list.")
        baseline = variants[0]
        allowed = {
            "deep_loss_enabled",
            "aging_cleanup_enabled",
            "capacity_cleanup_enabled",
            "max_open_bargains_per_asset",
            "unrealized_pnl_pct",
            "deep_loss_min_age_days",
            "deep_loss_required_reverse_level",
            "age_l3_min_age_days",
            "age_l2_min_age_days",
            "age_l1_min_age_days",
            "capacity_cleanup_min_age_days",
            "capacity_cleanup_required_reverse_level",
        }
        named_variants: list[SpotSweepVariant] = []
        for index, raw_variant in enumerate(raw_named_variants):
            item = _required_mapping(raw_variant, field_name=f"spot_sweep.variants[{index}]")
            name = str(item.get("name") or "").strip()
            if not name:
                raise ValueError(f"spot_sweep.variants[{index}].name is required.")
            unknown = sorted(set(item) - allowed - {"name"})
            if unknown:
                raise ValueError(f"Unsupported named variant parameters: {', '.join(unknown)}.")
            overrides = {key: value for key, value in item.items() if key != "name"}
            for key in (
                "deep_loss_enabled",
                "aging_cleanup_enabled",
                "capacity_cleanup_enabled",
            ):
                if key in overrides and not isinstance(overrides[key], bool):
                    raise ValueError(f"spot_sweep.variants[{index}].{key} must be true or false.")
            if "max_open_bargains_per_asset" in overrides:
                value = overrides["max_open_bargains_per_asset"]
                if value is not None:
                    parsed = int(value)
                    if parsed != value:
                        raise ValueError("max_open_bargains_per_asset must be an integer or null.")
                    overrides["max_open_bargains_per_asset"] = parsed
            if "capacity_cleanup_required_reverse_level" in overrides:
                value = overrides["capacity_cleanup_required_reverse_level"]
                parsed = int(value)
                if parsed != value:
                    raise ValueError(
                        "capacity_cleanup_required_reverse_level must be an integer."
                    )
                overrides["capacity_cleanup_required_reverse_level"] = parsed
            variant = replace(baseline, name=name, **overrides)
            replace(
                scenario.waiter_cleanup,
                deep_loss_enabled=variant.deep_loss_enabled,
                aging_cleanup_enabled=variant.aging_cleanup_enabled,
                capacity_cleanup_enabled=variant.capacity_cleanup_enabled,
                capacity_cleanup_required_reverse_level=(
                    variant.capacity_cleanup_required_reverse_level
                ),
                max_open_bargains_per_asset=variant.max_open_bargains_per_asset,
            )
            named_variants.append(variant)
        if len({variant.name for variant in named_variants}) != len(named_variants):
            raise ValueError("spot_sweep.variants names must be unique.")
        variants = named_variants

    default_replay_workers = min(
        max(1, os.cpu_count() or 1),
        max(1, len(variants)),
        2,
    )
    raw_replay_workers = payload.get("replay_max_workers")
    try:
        replay_max_workers = (
            int(raw_replay_workers)
            if raw_replay_workers is not None
            else default_replay_workers
        )
    except (TypeError, ValueError):
        replay_max_workers = default_replay_workers

    objective_order_raw = payload.get("objective_asset_order")
    if objective_order_raw is None:
        objective_asset_order = scenario.asset_order
    else:
        if not isinstance(objective_order_raw, list) or not objective_order_raw:
            raise ValueError("spot_sweep.objective_asset_order must be a non-empty list.")
        objective_asset_order = tuple(
            str(value).strip().upper() for value in objective_order_raw
        )
        if len(set(objective_asset_order)) != len(objective_asset_order):
            raise ValueError("spot_sweep.objective_asset_order must not contain duplicates.")
        expected_assets = set(scenario.asset_order)
        if set(objective_asset_order) != expected_assets:
            missing = sorted(expected_assets - set(objective_asset_order))
            unexpected = sorted(set(objective_asset_order) - expected_assets)
            raise ValueError(
                "spot_sweep.objective_asset_order must contain every scenario asset exactly once; "
                f"missing={missing}, unexpected={unexpected}."
            )

    return SpotSweepConfig(
        name=str(payload.get("name") or config_path.stem),
        config_path=config_path,
        base_config_path=base_config_path,
        output_dir=output_dir,
        scenario=scenario,
        variants=tuple(variants),
        objective_asset_order=objective_asset_order,
        market_data_workers=max(1, int(payload.get("market_data_workers", 3))),
        replay_parallel=bool(payload.get("replay_parallel", True)),
        replay_max_workers=max(1, replay_max_workers),
        resume=bool(payload.get("resume", True)),
        continue_on_error=bool(payload.get("continue_on_error", True)),
        artifact_mode=artifact_mode,
    )


def _scenario_for_variant(config: SpotSweepConfig, variant: SpotSweepVariant) -> SpotBacktestScenario:
    signal = replace(
        config.scenario.signal,
        levels_pct=variant.levels_pct,
        accumulation_levels_pct=variant.accumulation_levels_pct,
    )
    assets = config.scenario.assets
    if variant.minimum_holding_pct is not None:
        assets = tuple(
            replace(asset, minimum_holding_pct=variant.minimum_holding_pct)
            for asset in assets
        )
    if variant.accumulate_asset_pct is not None:
        asset_count = int(
            len(config.objective_asset_order) * variant.accumulate_asset_pct / 100 + 0.5
        )
        accumulate_asset_symbols = set(config.objective_asset_order[:asset_count])
        assets = tuple(
            replace(
                asset,
                trading_objective=(
                    "accumulate_asset"
                    if asset.symbol in accumulate_asset_symbols
                    else "accumulate_cash"
                ),
            )
            for asset in assets
        )
    progression = replace(
        config.scenario.progression,
        close_profit_pct=variant.close_profit_pct,
    )
    waiter_cleanup = replace(
        config.scenario.waiter_cleanup,
        deep_loss_unrealized_pnl_pct=variant.unrealized_pnl_pct,
        deep_loss_enabled=variant.deep_loss_enabled,
        deep_loss_min_age_days=variant.deep_loss_min_age_days,
        deep_loss_required_reverse_level=variant.deep_loss_required_reverse_level,
        max_open_bargains_per_asset=variant.max_open_bargains_per_asset,
        aging_cleanup_enabled=variant.aging_cleanup_enabled,
        aging_rules=(
            AgingCleanupRule(
                min_age_days=variant.age_l3_min_age_days,
                required_reverse_level=3,
            ),
            AgingCleanupRule(
                min_age_days=variant.age_l2_min_age_days,
                required_reverse_level=2,
            ),
            AgingCleanupRule(
                min_age_days=variant.age_l1_min_age_days,
                required_reverse_level=1,
            ),
        ),
        capacity_cleanup_min_age_days=variant.capacity_cleanup_min_age_days,
        capacity_cleanup_required_reverse_level=(
            variant.capacity_cleanup_required_reverse_level
        ),
        capacity_cleanup_enabled=variant.capacity_cleanup_enabled,
    )
    metadata = {
        **config.scenario.metadata,
        "sweep_name": config.name,
        "sweep_config": str(config.config_path),
        "sweep_levels_pct": list(variant.levels_pct),
        "sweep_accumulation_levels_pct": list(variant.accumulation_levels_pct),
        "sweep_accumulate_asset_pct": variant.accumulate_asset_pct,
        "sweep_objective_asset_order": list(config.objective_asset_order),
        "sweep_accumulate_asset_count": sum(
            asset.trading_objective == "accumulate_asset" for asset in assets
        ),
        "sweep_accumulate_cash_count": sum(
            asset.trading_objective == "accumulate_cash" for asset in assets
        ),
        "sweep_minimum_holding_pct": variant.minimum_holding_pct,
        "sweep_close_profit_pct": variant.close_profit_pct,
        "sweep_free_cash_retention_pct": variant.free_cash_retention_pct,
        "sweep_unrealized_pnl_pct": variant.unrealized_pnl_pct,
        "sweep_deep_loss_enabled": variant.deep_loss_enabled,
        "sweep_deep_loss_min_age_days": variant.deep_loss_min_age_days,
        "sweep_deep_loss_required_reverse_level": (
            variant.deep_loss_required_reverse_level
        ),
        "sweep_max_open_bargains_per_asset": variant.max_open_bargains_per_asset,
        "sweep_aging_cleanup_enabled": variant.aging_cleanup_enabled,
        "sweep_aging_min_age_days": {
            "l3": variant.age_l3_min_age_days,
            "l2": variant.age_l2_min_age_days,
            "l1": variant.age_l1_min_age_days,
        },
        "sweep_capacity_cleanup_min_age_days": (
            variant.capacity_cleanup_min_age_days
        ),
        "sweep_capacity_cleanup_required_reverse_level": (
            variant.capacity_cleanup_required_reverse_level
        ),
        "sweep_capacity_cleanup_enabled": variant.capacity_cleanup_enabled,
    }
    return replace(
        config.scenario,
        name=f"{config.name}-{variant.name}",
        initial_goal_policy="fixed",
        assets=assets,
        signal=signal,
        progression=progression,
        waiter_cleanup=waiter_cleanup,
        free_cash_retention_pct=variant.free_cash_retention_pct,
        output_dir=config.output_dir / "runs" / variant.name,
        metadata=metadata,
    )


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _resolved_scenario_matches(run_dir: Path, scenario: SpotBacktestScenario) -> bool:
    resolved_path = run_dir / "scenario.resolved.json"
    summary_path = run_dir / "summary.json"
    if not resolved_path.exists() or not summary_path.exists():
        return False
    try:
        payload = _read_json(resolved_path)
    except (OSError, ValueError, TypeError):
        return False
    stored = json.dumps(payload.get("scenario"), separators=(",", ":"), sort_keys=True)
    expected = json.dumps(scenario_as_dict(scenario), separators=(",", ":"), sort_keys=True)
    return stored == expected


def _summary_row(
    *,
    variant: SpotSweepVariant,
    scenario: SpotBacktestScenario,
    report: dict[str, Any],
    duration_seconds: float,
    resumed: bool,
) -> dict[str, Any]:
    portfolio = report["portfolio"]
    success = report["success_metrics"]
    reserve = success["free_reserve"]
    recovery = success["asset_recovery"]
    swings = report["swings"]
    accumulation = report["treasury_accumulation"]
    bargain_cash_flow = report.get("bargain_cash_flow") or {}
    cash_flow = bargain_cash_flow.get("overview") or {}
    cash_burn = bargain_cash_flow.get("cleanup_cash_burn") or {}
    cleanup = report["waiter_cleanup"]
    cleanup_accounting = cleanup.get("accounting") or {}
    return {
        "rank": None,
        "name": variant.name,
        "levels_pct": list(variant.levels_pct),
        "accumulation_levels_pct": list(variant.accumulation_levels_pct),
        "accumulate_asset_pct": variant.accumulate_asset_pct,
        "accumulate_asset_count": sum(
            asset.trading_objective == "accumulate_asset" for asset in scenario.assets
        ),
        "accumulate_cash_count": sum(
            asset.trading_objective == "accumulate_cash" for asset in scenario.assets
        ),
        "minimum_holding_pct": variant.minimum_holding_pct,
        "close_profit_pct": variant.close_profit_pct,
        "free_cash_retention_pct": variant.free_cash_retention_pct,
        "unrealized_pnl_pct": variant.unrealized_pnl_pct,
        "deep_loss_enabled": variant.deep_loss_enabled,
        "deep_loss_min_age_days": variant.deep_loss_min_age_days,
        "deep_loss_required_reverse_level": variant.deep_loss_required_reverse_level,
        "max_open_bargains_per_asset": variant.max_open_bargains_per_asset,
        "aging_cleanup_enabled": variant.aging_cleanup_enabled,
        "age_l3_min_age_days": variant.age_l3_min_age_days,
        "age_l2_min_age_days": variant.age_l2_min_age_days,
        "age_l1_min_age_days": variant.age_l1_min_age_days,
        "capacity_cleanup_min_age_days": variant.capacity_cleanup_min_age_days,
        "capacity_cleanup_required_reverse_level": (
            variant.capacity_cleanup_required_reverse_level
        ),
        "capacity_cleanup_enabled": variant.capacity_cleanup_enabled,
        "status": "ok",
        "resumed": resumed,
        "duration_seconds": duration_seconds,
        "output_dir": str(scenario.output_dir),
        "final_treasury_value": float(portfolio["final_treasury_value"]),
        "hodl_final_treasury_value": float(portfolio["hodl_final_treasury_value"]),
        "difference_vs_hodl": float(portfolio["difference_vs_hodl"]),
        "edge_vs_hodl_pct_points": float(portfolio["edge_vs_hodl_pct_points"]),
        "free_reserve_quote": float(reserve["quote"]),
        "free_reserve_pct": float(reserve["pct_of_initial_invested_capital"]),
        "retained_reserve_quote": float(reserve.get("retained_quote") or 0.0),
        "spendable_reserve_quote": float(
            reserve.get("spendable_quote", reserve["quote"])
        ),
        "weighted_effective_assets_pct": float(
            recovery["weighted_effective_quantity_pct"]
        ),
        "maximum_drawdown_pct": float(portfolio["maximum_treasury_drawdown_pct"]),
        "opened_bargains": int(swings["total_opened"]),
        "closed_bargains": int(
            swings.get(
                "total_closed",
                int(swings["total_opened"]) - int(swings["still_open"]),
            )
        ),
        "open_bargains": int(swings["still_open"]),
        "oldest_open_days": float(swings["oldest_open_days"] or 0.0),
        "realized_bargain_pnl": float(swings["realized_pnl_quote"]),
        "unrealized_open_pnl": float(swings["unrealized_open_pnl_quote"]),
        "cleanup_closes": int(cleanup["cleanup_closes_total"]),
        "cleanup_lifecycle_pnl": float(
            cleanup_accounting.get("lifecycle_pnl_quote") or 0.0
        ),
        "cleanup_restored_pnl": float(
            cleanup_accounting.get("restored_inventory_pnl_quote") or 0.0
        ),
        "cleanup_unrestored_pnl": float(
            cleanup_accounting.get("inventory_residual_pnl_quote") or 0.0
        ),
        "cleanup_inventory_deficit_value": float(
            cleanup_accounting.get("inventory_deficit_market_value_quote") or 0.0
        ),
        "bargain_cash_released": float(cash_flow.get("cash_released_quote") or 0.0),
        "bargain_spendable_top_ups": float(
            cash_flow.get("spendable_top_up_quote") or 0.0
        ),
        "net_bargain_cash": float(cash_flow.get("net_cash_change_quote") or 0.0),
        "gross_cleanup_top_up": float(
            cash_burn.get("gross_cleanup_top_up_quote") or 0.0
        ),
        "cleanup_cash_released": float(
            cash_burn.get("cleanup_cash_released_quote") or 0.0
        ),
        "net_cleanup_cash_consumed": float(
            cash_burn.get("net_cleanup_cash_consumed_quote") or 0.0
        ),
        "positive_cleanup_cash_consumed": float(
            cash_burn.get("positive_cleanup_cash_consumed_quote") or 0.0
        ),
        "gross_profit_cash_generated": float(
            cash_burn.get("gross_profit_cash_generated_quote") or 0.0
        ),
        "cleanup_cash_burn_ratio_pct": cash_burn.get("ratio_pct"),
        "capacity_blocked_evaluations": int(
            (cleanup.get("capacity") or {}).get("capacity_blocked_evaluations") or 0
        ),
        "unique_capacity_blocked_opportunities": int(
            (cleanup.get("capacity") or {}).get(
                "unique_capacity_blocked_opportunities"
            )
            or 0
        ),
        "capacity_cleanup_closes": int(
            (cleanup.get("capacity") or {}).get("capacity_cleanup_actions") or 0
        ),
        "capacity_cleanup_marks": int(
            (cleanup.get("capacity") or {}).get("capacity_cleanup_marks") or 0
        ),
        "open_bargains_30_plus": int(
            (cleanup.get("open_bargains") or {}).get("age_30_plus") or 0
        ),
        "open_bargains_60_plus": int(
            (cleanup.get("open_bargains") or {}).get("age_60_plus") or 0
        ),
        "open_bargains_90_plus": int(
            (cleanup.get("open_bargains") or {}).get("age_90_plus") or 0
        ),
        "open_bargains_180_plus": int(
            (cleanup.get("open_bargains") or {}).get("age_180_plus") or 0
        ),
        "p90_open_days": float(
            (cleanup.get("open_bargains") or {}).get("p90_age_days") or 0.0
        ),
        "restore_cost_quote": float(
            (cleanup.get("capital_lock") or {}).get(
                "value_required_to_restore_sell_inventory"
            )
            or 0.0
        ),
        "accumulation_spendable_deployed": float(
            (accumulation.get("overview") or {}).get("spendable_cash_deployed_quote")
            or 0.0
        ),
        "accumulated_asset_quantities": {
            symbol: float(metrics.get("net_asset_acquired") or 0.0)
            for symbol, metrics in (accumulation.get("per_asset") or {}).items()
        },
    }


def _rank_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    succeeded = [dict(row) for row in rows if row.get("status") == "ok"]
    succeeded.sort(
        key=lambda row: (
            -float(row["edge_vs_hodl_pct_points"]),
            -float(row["weighted_effective_assets_pct"]),
            -float(row["free_reserve_pct"]),
        )
    )
    for rank, row in enumerate(succeeded, start=1):
        row["rank"] = rank
    failures = [dict(row) for row in rows if row.get("status") != "ok"]
    return succeeded + failures


def _pareto_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in rows
        if row.get("status") == "ok"
        and row.get("cleanup_cash_burn_ratio_pct") is not None
        and not str(row.get("name") or "").startswith("G-")
    ]
    frontier = []
    for candidate in candidates:
        edge = float(candidate["edge_vs_hodl_pct_points"])
        burn = float(candidate["cleanup_cash_burn_ratio_pct"])
        dominated = any(
            float(other["edge_vs_hodl_pct_points"]) >= edge
            and float(other["cleanup_cash_burn_ratio_pct"]) <= burn
            and (
                float(other["edge_vs_hodl_pct_points"]) > edge
                or float(other["cleanup_cash_burn_ratio_pct"]) < burn
            )
            for other in candidates
            if other is not candidate
        )
        if not dominated:
            frontier.append(dict(candidate))
    return sorted(
        frontier,
        key=lambda row: (
            -float(row["edge_vs_hodl_pct_points"]),
            float(row["cleanup_cash_burn_ratio_pct"]),
        ),
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0])
    for row in rows[1:]:
        fieldnames.extend(key for key in row if key not in fieldnames)
    with path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, separators=(",", ":"))
                    if isinstance(value, (list, dict))
                    else value
                    for key, value in row.items()
                }
            )


def _comparison_html(payload: dict[str, Any]) -> str:
    data = json.dumps(payload, separators=(",", ":"), sort_keys=True).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scrooge Spot Sweep</title><style>
:root{{--bg:#080c11;--panel:#111821;--line:#293647;--ink:#edf2f7;--muted:#8d9bad;--gold:#e8b84a;--green:#48d6a2;--red:#ff647f}}
*{{box-sizing:border-box}}body{{margin:0;background:repeating-linear-gradient(135deg,#080c11,#080c11 12px,#0a0f15 12px,#0a0f15 24px);color:var(--ink);font:13px ui-monospace,SFMono-Regular,Menlo,monospace}}
main{{width:min(1500px,calc(100% - 28px));margin:28px auto 60px}}header,.panel{{border:1px solid var(--line);border-radius:18px;background:rgba(17,24,33,.97)}}header{{padding:28px;background:linear-gradient(125deg,#351020,#111923);margin-bottom:18px}}h1{{margin:8px 0;font-size:34px}}p{{color:var(--muted)}}.eyebrow{{color:var(--gold);letter-spacing:.14em;text-transform:uppercase}}.panel{{padding:18px;overflow:auto}}table{{width:100%;border-collapse:collapse;min-width:1120px}}th,td{{padding:11px 10px;border-top:1px solid var(--line);text-align:right;white-space:nowrap}}th{{color:var(--muted);font-weight:400;position:sticky;top:0;background:var(--panel)}}th:nth-child(2),td:nth-child(2){{text-align:left}}tr:first-child td{{color:var(--green);font-weight:700}}.positive{{color:var(--green)}}.negative{{color:var(--red)}}@media(max-width:700px){{h1{{font-size:26px}}}}
</style></head><body><main><header><span class="eyebrow">Scrooge Research / Spot Parameter Sweep</span><h1 id="title"></h1><p id="meta"></p></header><section class="panel"><table><thead><tr><th>Rank</th><th>Bargain Levels</th><th>Accumulation Levels</th><th>Asset Policy Mix</th><th>Minimum Hold</th><th title="Gross favorable price move required to close a Bargain">Bargain Goal</th><th>Retention</th><th>Deep Loss</th><th>Edge</th><th>Edge pp</th><th>Final</th><th>Free Reserve</th><th>Weighted Effective Assets</th><th>Cleanup Lifecycle PnL</th><th>Inventory Deficit</th><th>Open</th><th>Oldest</th><th>Drawdown</th><th>Runtime</th></tr></thead><tbody id="rows"></tbody></table></section></main>
<script id="data" type="application/json">{data}</script><script>
const d=JSON.parse(document.getElementById('data').textContent),money=v=>`${{v<0?'-':''}}$${{Math.abs(v).toLocaleString('en-US',{{minimumFractionDigits:2,maximumFractionDigits:2}})}}`,pct=v=>`${{v>=0?'+':''}}${{v.toFixed(2)}}%`,tone=v=>v>0?'positive':v<0?'negative':'';
document.getElementById('title').textContent=d.name;document.getElementById('meta').textContent=`${{d.start}} to ${{d.end}} | ${{d.completed}}/${{d.total}} completed`;
document.getElementById('rows').innerHTML=d.rows.filter(r=>r.status==='ok').map(r=>`<tr><td>${{r.rank}}</td><td>${{r.levels_pct.join(' / ')}}</td><td>${{r.accumulation_levels_pct.join(' / ')}}</td><td>${{r.accumulate_asset_pct===null?'Per asset':`${{pct(r.accumulate_asset_pct)}} (${{r.accumulate_asset_count}}/${{r.accumulate_asset_count+r.accumulate_cash_count}})`}}</td><td>${{r.minimum_holding_pct===null?'Per asset':pct(r.minimum_holding_pct)}}</td><td>${{pct(r.close_profit_pct)}}</td><td>${{pct(r.free_cash_retention_pct)}}</td><td>${{pct(r.unrealized_pnl_pct)}}</td><td class="${{tone(r.difference_vs_hodl)}}">${{money(r.difference_vs_hodl)}}</td><td class="${{tone(r.edge_vs_hodl_pct_points)}}">${{pct(r.edge_vs_hodl_pct_points)}}</td><td>${{money(r.final_treasury_value)}}</td><td>${{money(r.free_reserve_quote)}} · protected ${{money(r.retained_reserve_quote||0)}} · spendable ${{money(r.spendable_reserve_quote||0)}}</td><td>${{pct(r.weighted_effective_assets_pct)}}</td><td class="${{tone(r.cleanup_lifecycle_pnl)}}">${{money(r.cleanup_lifecycle_pnl)}}</td><td>${{money(r.cleanup_inventory_deficit_value)}}</td><td>${{r.open_bargains}}</td><td>${{r.oldest_open_days.toFixed(1)}}d</td><td>${{pct(r.maximum_drawdown_pct)}}</td><td>${{(r.duration_seconds/60).toFixed(1)}}m</td></tr>`).join('');
</script></body></html>"""


def _write_comparison(config: SpotSweepConfig, rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = _rank_rows(rows)
    frontier = _pareto_rows(ranked)
    frontier_names = {row["name"] for row in frontier}
    for row in ranked:
        row["pareto_efficient"] = row.get("name") in frontier_names
    payload = {
        "name": config.name,
        "generated_at": datetime.now(UTC).isoformat(),
        "config": str(config.config_path),
        "base_config": str(config.base_config_path),
        "start": config.scenario.start.isoformat(),
        "end": config.scenario.end.isoformat(),
        "total": len(config.variants),
        "completed": sum(row.get("status") == "ok" for row in ranked),
        "failed": sum(row.get("status") == "failed" for row in ranked),
        "rows": ranked,
    }
    config.output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(config.output_dir / "comparison.json", payload)
    _write_csv(config.output_dir / "comparison.csv", ranked)
    _write_json(config.output_dir / "pareto_frontier.json", frontier)
    _write_csv(config.output_dir / "pareto_frontier.csv", frontier)
    (config.output_dir / "comparison.html").write_text(_comparison_html(payload), encoding="utf-8")
    return payload


def _write_sweep_state(
    config: SpotSweepConfig,
    manifest_path: Path,
    rows_by_name: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    manifest = {
        "name": config.name,
        "config": str(config.config_path),
        "updated_at": datetime.now(UTC).isoformat(),
        "rows": list(rows_by_name.values()),
    }
    _write_json(manifest_path, manifest)
    return _write_comparison(config, list(rows_by_name.values()))


def _run_sweep_variant(
    config: SpotSweepConfig,
    variant: SpotSweepVariant,
    dataset: SpotHistoricalDataset,
    *,
    progress_position: int,
) -> dict[str, Any]:
    scenario = _scenario_for_variant(config, variant)
    started_at = time.monotonic()
    progress = SpotReplayProgress(
        asset_count=len(scenario.asset_order),
        description=f"[{variant.name}] Replay",
        position=progress_position,
        leave=False,
    )
    try:
        result = SpotPortfolioBacktester(scenario, dataset).run(progress=progress)
        artifacts = write_spot_backtest_artifacts(
            result,
            scenario.output_dir,
            artifact_mode=config.artifact_mode,
        )
        return _summary_row(
            variant=variant,
            scenario=scenario,
            report=artifacts["report"],
            duration_seconds=time.monotonic() - started_at,
            resumed=False,
        )
    finally:
        if progress.bar is not None:
            progress.bar.close()


def _initialize_sweep_worker(progress_lock: Any | None = None) -> None:
    if progress_lock is not None:
        tqdm.set_lock(progress_lock)


def _run_sweep_worker_task(
    variant: SpotSweepVariant,
    progress_position: int,
) -> dict[str, Any]:
    if _SWEEP_WORKER_CONFIG is None or _SWEEP_WORKER_DATASET is None:
        raise RuntimeError("Spot sweep worker did not inherit the shared replay context.")
    return _run_sweep_variant(
        _SWEEP_WORKER_CONFIG,
        variant,
        _SWEEP_WORKER_DATASET,
        progress_position=progress_position,
    )


def _failed_row(
    variant: SpotSweepVariant,
    scenario: SpotBacktestScenario,
    exc: BaseException,
) -> dict[str, Any]:
    return {
        "rank": None,
        "name": variant.name,
        "levels_pct": list(variant.levels_pct),
        "accumulation_levels_pct": list(variant.accumulation_levels_pct),
        "minimum_holding_pct": variant.minimum_holding_pct,
        "status": "failed",
        "resumed": False,
        "duration_seconds": 0.0,
        "output_dir": str(scenario.output_dir),
        "error": f"{type(exc).__name__}: {exc}",
    }


def run_spot_sweep(
    config: SpotSweepConfig,
    *,
    force: bool = False,
) -> dict[str, Any]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = config.output_dir / "manifest.json"
    rows_by_name: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        try:
            previous = _read_json(manifest_path)
            rows_by_name = {
                str(row["name"]): row
                for row in previous.get("rows", [])
                if isinstance(row, dict) and row.get("name")
            }
        except (OSError, ValueError, TypeError):
            rows_by_name = {}
    variant_names = {variant.name for variant in config.variants}
    rows_by_name = {
        name: row for name, row in rows_by_name.items() if name in variant_names
    }

    print("Loading shared Spot market data...", file=sys.stderr, flush=True)
    market_progress = SpotMarketDataProgressBars()
    try:
        dataset = BinanceSpotHistoricalAdapter(config.scenario.data_cache_dir).load(
            config.scenario,
            progress=market_progress,
            max_workers=config.market_data_workers,
        )
    finally:
        market_progress.close()
    outer = tqdm(
        total=len(config.variants),
        desc="Spot Sweep",
        unit="run",
        dynamic_ncols=True,
        position=0,
    )
    pending: list[SpotSweepVariant] = []
    try:
        for variant in config.variants:
            scenario = _scenario_for_variant(config, variant)
            run_dir = scenario.output_dir
            can_resume = config.resume and _resolved_scenario_matches(run_dir, scenario)
            if can_resume and not force:
                report = _read_json(run_dir / "summary.json")
                previous_row = rows_by_name.get(variant.name, {})
                rows_by_name[variant.name] = _summary_row(
                    variant=variant,
                    scenario=scenario,
                    report=report,
                    duration_seconds=float(previous_row.get("duration_seconds") or 0.0),
                    resumed=True,
                )
                outer.set_postfix_str(f"{variant.name} resumed", refresh=False)
                outer.update(1)
                _write_sweep_state(config, manifest_path, rows_by_name)
                continue
            if run_dir.exists() and (run_dir / "summary.json").exists() and not force:
                raise RuntimeError(
                    f"Existing run {run_dir} was produced by a different scenario; use --force to replace it."
                )
            pending.append(variant)

        parallel_enabled = config.replay_parallel and len(pending) > 1
        max_workers = max(1, min(config.replay_max_workers, len(pending)))
        if parallel_enabled and "fork" not in multiprocessing.get_all_start_methods():
            print(
                "Spot replay parallelism requires the fork start method; falling back to one worker.",
                file=sys.stderr,
                flush=True,
            )
            parallel_enabled = False

        if parallel_enabled:
            print(
                f"Replaying {len(pending)} Spot variants with {max_workers} workers...",
                file=sys.stderr,
                flush=True,
            )
            fork_context = multiprocessing.get_context("fork")
            progress_lock = fork_context.RLock()
            tqdm.set_lock(progress_lock)
            global _SWEEP_WORKER_CONFIG, _SWEEP_WORKER_DATASET
            _SWEEP_WORKER_CONFIG = config
            _SWEEP_WORKER_DATASET = dataset
            futures: dict[Future[dict[str, Any]], tuple[SpotSweepVariant, int]] = {}
            variant_iterator = iter(pending)
            try:
                with ProcessPoolExecutor(
                    max_workers=max_workers,
                    mp_context=fork_context,
                    initializer=_initialize_sweep_worker,
                    initargs=(progress_lock,),
                ) as executor:
                    for slot in range(max_workers):
                        variant = next(variant_iterator, None)
                        if variant is None:
                            break
                        future = executor.submit(_run_sweep_worker_task, variant, slot + 1)
                        futures[future] = (variant, slot)

                    while futures:
                        completed_future = next(as_completed(tuple(futures)))
                        variant, slot = futures.pop(completed_future)
                        scenario = _scenario_for_variant(config, variant)
                        try:
                            rows_by_name[variant.name] = completed_future.result()
                            outer.set_postfix_str(
                                f"{variant.name} edge={rows_by_name[variant.name]['edge_vs_hodl_pct_points']:+.2f}pp",
                                refresh=False,
                            )
                        except Exception as exc:
                            rows_by_name[variant.name] = _failed_row(variant, scenario, exc)
                            if not config.continue_on_error:
                                raise
                        finally:
                            outer.update(1)
                            _write_sweep_state(config, manifest_path, rows_by_name)

                        next_variant = next(variant_iterator, None)
                        if next_variant is not None:
                            future = executor.submit(
                                _run_sweep_worker_task,
                                next_variant,
                                slot + 1,
                            )
                            futures[future] = (next_variant, slot)
            finally:
                _SWEEP_WORKER_CONFIG = None
                _SWEEP_WORKER_DATASET = None
        else:
            for variant in pending:
                scenario = _scenario_for_variant(config, variant)
                try:
                    rows_by_name[variant.name] = _run_sweep_variant(
                        config,
                        variant,
                        dataset,
                        progress_position=1,
                    )
                    outer.set_postfix_str(
                        f"{variant.name} edge={rows_by_name[variant.name]['edge_vs_hodl_pct_points']:+.2f}pp",
                        refresh=False,
                    )
                except Exception as exc:
                    rows_by_name[variant.name] = _failed_row(variant, scenario, exc)
                    if not config.continue_on_error:
                        raise
                finally:
                    outer.update(1)
                    _write_sweep_state(config, manifest_path, rows_by_name)
    finally:
        outer.close()
    return _write_comparison(config, list(rows_by_name.values()))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a resumable Spot parameter sweep.")
    parser.add_argument("--config", required=True, help="Spot sweep YAML config.")
    parser.add_argument("--output", help="Override sweep artifact directory.")
    parser.add_argument("--force", action="store_true", help="Rerun and replace completed variants.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and list variants without loading data.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = load_spot_sweep_config(args.config, output_override=args.output)
    if args.dry_run:
        print(
            f"{config.name}: {len(config.variants)} variants, "
            f"{config.scenario.start.isoformat()} to {config.scenario.end.isoformat()}"
        )
        for variant in config.variants:
            asset_policy = (
                f"{variant.accumulate_asset_pct:g}%"
                if variant.accumulate_asset_pct is not None
                else "per-asset"
            )
            print(
                f"  {variant.name}: levels "
                f"{', '.join(f'{value:g}' for value in variant.levels_pct)}; "
                f"accumulation levels "
                f"{', '.join(f'{value:g}' for value in variant.accumulation_levels_pct)}; "
                f"asset policy {asset_policy}; "
                f"Bargain Goal {variant.close_profit_pct:g}% gross; "
                f"retention {variant.free_cash_retention_pct:g}%; "
                f"deep loss {variant.unrealized_pnl_pct:g}%"
            )
        return 0

    payload = run_spot_sweep(config, force=args.force)
    print(f"Spot sweep artifacts: {config.output_dir}")
    if payload["rows"]:
        winner = next((row for row in payload["rows"] if row.get("status") == "ok"), None)
        if winner is not None:
            print(
                f"Winner: {'/'.join(f'{value:g}' for value in winner['levels_pct'])} | "
                f"Bargain Goal {winner['close_profit_pct']:g}% | "
                f"retention {winner['free_cash_retention_pct']:g}% | "
                f"deep loss {winner['unrealized_pnl_pct']:g}% | "
                f"Edge vs HODL {winner['edge_vs_hodl_pct_points']:+.2f} pp "
                f"(${winner['difference_vs_hodl']:+,.2f})"
            )
    return 1 if payload["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
