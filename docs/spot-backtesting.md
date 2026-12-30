# Spot Treasury Backtesting

The Spot research engine replays the production Treasury domain over an isolated historical portfolio. It never submits orders or reads mutable production state during a run.

## Replay scope

The standard runner uses the [Treasury](spot-trading.md) buyback lifecycle.
The research template and exports use `strategy.progression.initial_goal_policy: pure_rv`
with `close_profit_pct: 5` as the fallback. `--close-profit-pct 5` or
`--close-profit-pct 10` selects a fixed initial Goal control. Numeric Goal sweeps
and older scenarios specifying only `close_profit_pct` retain fixed initial Goals.
Historical **backtest** scenarios explicitly
enabling `waiter_cleanup` retain fixed-Goal planning; pass `--disable-cleanup`
to replay them with current rules. The live loader ignores validated legacy
Cleanup settings, including the old six-day threshold.

## What Is Shared With Live

Live and research call the same implementations for:

- rolling 24-hour levels and tranches in `core/spot_signal.py`;
- Policy eligibility and action selection in `core/spot_strategy.py`;
- campaign capacity and profitable-close planning in `core/spot_progression.py`;
- Bargain economics and Target proposals in `core/spot_swing.py`;
- SELL sizing in `core/spot_regime.py`;
- UTC daily features in `core/spot_indicators.py` and market effects, buyback state,
  trigger checks and inventory settlement in `core/spot_buyback.py`;
- Binance quantity and notional rules in `core/spot_execution_rules.py`.

Replay replaces the clock, market source, executor, persistence adapter, and reporting. Bargain and accumulation ladders are configured independently through `levels_pct` and `accumulation_levels_pct`; older scenarios without the latter inherit their Bargain levels. A scenario or sweep may deliberately override those values; research files are not live configuration.

## Market And Fill Model

- Source: Binance Spot klines from `/api/v3/klines`, never Futures candles.
- Default interval: `1m`.
- Time: all scenario boundaries and candles are UTC.
- Warm-up: at least 24 hours before the requested start; warm-up cannot trade or mutate balances.
- Decision: after candle N closes, using only observations known by that close.
- Fill: candle N+1 open, adjusted by configured slippage and fee. A buyback above
  its trigger is rejected. Replay checks exchange filters and committed funding;
  historical candles cannot establish actual FOK liquidity.
- Use `1m` for live observation frequency. Coarser scenarios update Peak only
  at their candle closes. Daily effects use the previous completed UTC day.
- The initial Goal lasts 14 full days from SELL. Weekly deductions increase
  every eight steps. Once Armed, only a pullback of RV20 from the observed peak
  qualifies for buyback. There is no age timeout.
- Level price progression: each later SELL level must improve on the preceding SELL price. A deeper standalone accumulation must meet its own configured improvement (3% cheaper in the template). Rejected levels remain unconsumed.
- Rolling reference: the close approximately 24 hours before the decision.
- Entry cost: first candle open at scenario start; legacy scenario `entry_cost` does not control replay cost basis.
- End: open Bargains remain marked to market unless the analysis-only `force_close_at_end` option is enabled.

All assets share one USDT pool. Buybacks precede new allocations, with deterministic
asset ordering. When BTC EMA50 and asset directional ADX14 are both Up, the
five-Bargain limit applies to new openings only. Otherwise inventory and exchange
limits determine capacity.

### Missing Candles

Asset-specific gaps abort replay because filling them would invent relative price behavior. A gap that is identical across every configured market is treated as an exchange-wide outage: candles are flat-filled for valuation continuity and marked unavailable, so the repaired interval cannot signal or trade. A common gap at a boundary that cannot be valued still aborts.

This distinction keeps a known market-wide Binance outage from destroying a multi-year run without hiding missing data for one coin.

## Execution And Accounting

The simulator applies current cached Binance symbol filters because historical filter versions are generally unavailable. It quantizes orders, checks minimum quantity/notional, charges the configured fee, and applies configured slippage. Opening also checks that the projected target close should remain exchange-valid.

Automatic SELL-origin buybacks use only their own committed quote. A shortfall
leaves Target unchanged. Subsequent gains and standalone accumulation repair
that asset's deficit before Target can grow. Cash buybacks may use their own
surplus to recover missing units. `recovery_gap_pct` divides the total marked
deficit by total marked Target value, using ending prices and positive Targets.

`free_cash_retention_pct` is an accrual policy. It protects that share of eligible positive `accumulate_cash` settlement gain, not that share of the entire current reserve. `accumulate_asset` gain is finalized in asset units and ratchets Target exactly once.

The simulator charges its configured fee in USDT. Core accounting preserves native third-asset fee data when supplied, but replay does not invent historical BNB conversion rates.

### Reading the final value

`equity.csv` records physical holdings at market prices plus all cash. Its
last point is `portfolio.pre_buyback_treasury_value`. The headline Return
uses `portfolio.final_treasury_value` (`post_committed_buyback`). For each
open SELL, add the smaller of its remaining quantity and the quantity its
own committed cash could buy at the final price including fees. Mark these
effective holdings and add uncommitted cash. This valuation does not create
fills or close Bargains. Maximum drawdown follows the simulated equity path.

Profit Factor uses closed Bargains. Marked Bargain PnL includes open exposure;
it differs from portfolio gain, which also reflects changes in asset prices.
For a continuous multi-phase run, carry the actual portfolio across boundaries
and apply the terminal valuation only at the end.

## Export And Run

To initialize the ten template assets at equal values and zero starting cash:

```bash
./scrooge-env/bin/python -B -m backtest.spot_runner \
  --config config/spot_backtest.template.yaml --per-asset-usdt 1000
```

Opening quantity equals Target at the first open. There is no later rebalancing.
The template gives each asset a 40% floor, charges 0.1% per fill and applies
5 bps slippage. XRP, ATOM, DOT, ETH and SOL accumulate asset; NEAR, ICP,
DYDX, FIL and BNB accumulate cash. The template contains zero quantities,
so supply `--per-asset-usdt` or fund the YAML before running it.

Export a snapshot into a static scenario. Use a **disposable writable copy**
of a consistent backup: the portfolio loader can apply migrations and
accounting backfills. Export starts a new simulation with those holdings and
policies; it does not resume live Bargains, reservations or checkpoints.
Set `SPOT_DB_COPY` to the copy's absolute path before running:

```bash
SCROOGE_DB_PATH="${SPOT_DB_COPY:?Set the disposable database path}" \
./scrooge-env/bin/python -m backtest.spot_runner \
  --export-current runtime/current-treasury-spot.yaml \
  --start 2025-10-07 --end 2026-10-07
```

Review quantities, cost bases, custody, policies, reserve, and objectives in the generated YAML. The replay will not consult the production database again.

Run an explicit period:

```bash
./scrooge-env/bin/python -m backtest.spot_runner \
  --config runtime/current-treasury-spot.yaml \
  --start 2025-10-07 --end 2026-10-07
```

### Independent rolling windows

`backtest.rolling` uses full UTC windows with an exclusive end. It writes one
CSV row per start and refuses to overwrite existing files. Each window starts
with fresh positions, balances and strategy state. Daily history is shared.
Overlapping results are correlated. The default length is 365 days; override
with `--days`. Use `--step daily` or `--step monthly` and `--workers N` as needed.

```bash
# Spot: 48 monthly starts; reset holdings and Targets at each window's first open.
./scrooge-env/bin/python -B -m backtest.rolling spot \
  --config config/spot_backtest.template.yaml --per-asset-usdt 1000 \
  --start 2021-10-01 --end 2026-09-29 --output runtime/rolling-spot.csv

# Futures: 731 daily starts over 1,095 days. Provide an existing UTC stream
# spanning the full range; the default 30-day run is too short.
./scrooge-env/bin/python -B -m backtest.rolling futures \
  --config config/backtest.yaml --events "${FUTURES_EVENTS:?Set the event stream path}" \
  --start 2023-10-01 --end 2026-09-30 --output runtime/rolling-futures.csv
```

For Spot, omit `--per-asset-usdt` to preserve funded YAML holdings. Futures
requires a simulated realtime configuration and a Scrooge JSONL event stream
covering every requested UTC day, including the configured indicators and ticks.
Each Futures window warms its intrabar indicators from its own events. BTCUSDT
uses closed BTC Spot daily votes for entry sizing in both the standard realtime
backtest and Rolling. Daily candles are cached
locally; an uncached range requires Binance public market data.

### Relative presets

```bash
./scrooge-env/bin/python -m backtest.spot_runner \
  --config runtime/current-treasury-spot.yaml --preset 6m --end 2026-10-07

./scrooge-env/bin/python -m backtest.spot_runner \
  --config runtime/current-treasury-spot.yaml --preset 1y --end 2026-10-07
```

## Parameter Sweeps

`backtest.spot_sweep` expands a Cartesian grid over Bargain levels, accumulation levels, objective policy mix, minimum asset holding, Bargain Goal, cash retention, and cleanup parameters. `accumulation_levels_pct` can be swept without changing `levels_pct`. `minimum_holding_pct` applies one policy floor to every asset in a variant. `accumulate_asset_pct` selects a nested share of assets from `objective_asset_order`; selected assets use `accumulate_asset` and the remainder use `accumulate_cash`. The percentage is based on asset count and rounds to the nearest whole asset, so reports retain both the requested percentage and actual counts. Without this dimension, each asset keeps its base-scenario objective. Market data is loaded once and shared; each variant receives isolated artifacts. Completed matching variants resume automatically.

For example, save this as `runtime/spot-sweep.yaml` next to the reviewed,
funded export above. Relative paths resolve from the sweep file.

```yaml
spot_sweep:
  base_config: current-treasury-spot.yaml
  output_dir: spot_backtests/goal-comparison
  parameter_grid:
    close_profit_pct: [4, 5, 10]
```

```bash
./scrooge-env/bin/python -m backtest.spot_sweep --config runtime/spot-sweep.yaml --dry-run
```

Remove `--dry-run` to run the validated matrix.

Useful controls:

- `--dry-run` validates and lists the matrix without loading candles.
- `--force` deliberately reruns completed variants.
- `market_data_workers` parallelizes independent asset loading.
- `replay_parallel` and `replay_max_workers` parallelize variants, not actions inside one portfolio.

Ordinary sweeps rank by Edge vs HODL, then effective quantity recovery
weighted by starting asset value, then free reserve as a percentage of
initial invested capital. Higher values rank first.

## Cross-Regime Sweeps

Use `backtest.spot_regime_selection` to discover non-overlapping Bull, Neutral,
and Bear windows from HODL behavior. Freeze those periods before inspecting
strategy results. Copy the sweep to `runtime/spot-regimes.yaml`, choose a
different `output_dir`, and add `spot_sweep.regimes` with `bull`, `neutral`
and `bear` mappings, each containing `start` and exclusive `end` dates.
For HODL-based discovery, the selection command also requires
`spot_sweep.regime_selection.common_history` with `start` and `end`.
Supply provisional non-overlapping windows, run selection, then freeze
the selected dates before comparing candidates.

```bash
./scrooge-env/bin/python -m backtest.spot_regime_sweep \
  --config runtime/spot-regimes.yaml --dry-run
```

Every candidate is replayed over all three frozen regimes. Ranking uses:

1. mean Edge vs HODL across regimes;
2. worst-regime Edge vs HODL;
3. number of regimes beating HODL;
4. worst-regime effective asset quantity;
5. mean fee drag.

The report labels a candidate robust only when its worst regime has non-negative Edge. This is a model-selection aid, not proof of future performance. Do not repeatedly redefine regimes around a preferred result.

## Artifacts

A standalone replay writes:

- `scenario.resolved.json` and `scenario.resolved.yaml`;
- `summary.json`, `report.md`, and self-contained `report.html`;
- `equity.csv`, `monthly.csv`, and `per_asset_summary.json`;
- `swings.json`, `executions.csv`, `signals.csv`, and `actions.csv`;
- `treasury_accumulation.json` and `treasury_accumulation.csv`;
- `sell_campaigns.json`, `sell_campaigns.csv`, `inventory.csv`, and `target_history.csv`;
- `waiter_cleanup.json`, `waiter_cleanup_reasons.csv`, `deferred_candidates.csv`, `rejections.csv`, and `final_state.json`.

`deferred_candidates.csv` aggregates exchange-filtered strategy candidates by action, cycle, level, and reason. Its `evaluation_count` records repeated candle evaluations without treating them as submitted or rejected orders.

A sweep additionally writes resumable `manifest.json` plus `comparison.json`, `comparison.csv`, Markdown, and HTML reports. Regime sweeps preserve per-candidate, per-regime directories and a combined summary.

Rebuild HTML without replaying:

```bash
./scrooge-env/bin/python -m backtest.spot_report_html \
  "${SPOT_RUN_DIR:?Set the full artifact directory}"
```

## Realism And Interpretation

**Reproducibility caveat:** the standard runner and the archived research
adapter produced different results on the continuous 2022-07-18 to
2024-07-17 UTC window (exclusive end, Initial Goal 10%, equal $1,000 starts):
+79.72% versus +92.96% respectively, with the same +69.94% HODL. The cause
remains unresolved. Compare candidates within the same engine and input
snapshot. Keep the revision, scenario, filter snapshot and data alongside
the results. Historical reports do not establish parity with the live bot.

- A one-minute decision and next-open fill can differ from a live rolling-ticker order by several percent on a fast swing.
- Slippage is fixed by scenario, while real spread, impact, latency, and partial liquidity vary.
- Current exchange filters stand in for historical filters.
- Balances and fills are deterministic; live reconciliation and network uncertainty are absent.
- Market-wide gaps are made non-tradable, but surrounding candle OHLC still cannot describe intraminute path.
- Fees in a third asset cannot be valued exactly without another historical market.
- HODL is calculated from the same starting portfolio and period; it is not a cash-only benchmark.
- Portfolio drawdown is dominated by mark-to-market asset prices and should not be treated as a direct measure of platform correctness.

For this project's Spot swing use case, a few percent of execution error on an individual swing is an accepted approximation. Promote a parameter only after it remains sensible across untouched periods, frozen regimes, fees/slippage perturbations, and neighboring parameter values.
