# Scrooge

Scrooge is a live Binance trading and treasury system with two primary parts:

- **Office / Futures** - event-driven Binance USD-M Futures trading, supervision, and risk management.
- **Treasury / Spot** - Spot holdings, custody, policies, progressive Bargains, and protected cash.

The live systems share the control plane, SQLite runtime storage, Redis command channel, Ledger, and the common `core/` package while keeping their strategy state and accounting separate. `core/` is Scrooge's application kernel for both Office / Futures and Treasury / Spot across live and research modes; live exchange orchestration remains in `bot/`.

Backtesting is a separate, auxiliary research mode. The `backtest/` package replays Futures and Spot strategies, compares candidates, runs parameter and regime sweeps, and generates reports without becoming part of live execution.

## Structure

```text
scrooge/
├── api/                     # FastAPI control plane backend
├── frontend/                # Next.js control plane frontend
├── bot/                     # Live runtime, control polling, and exchange adapters
├── ops/                     # On-demand diagnostics and operator-led reconciliation
├── core/                    # Office and Treasury rules, accounting, persistence, events, and Ledger
├── backtest/                # Auxiliary Futures and Spot research mode
├── config/                  # Live/backtest/compare/grid configs
├── docs/                    # Runtime, Spot Treasury, and backtest contracts
├── docker/                  # Dockerfiles and entrypoints
├── requirements/            # Split dependency sets
├── runtime/                 # Local runtime/backtest artifacts (gitignored)
├── docker-compose.yml
├── docker-compose.stand.yml # Local stand/debug override with bind-mounted ./runtime
└── main.py                  # Thin entry shim
```

## Live Systems

### Office / Futures

Office is the live Binance USD-M Futures book. It owns the current leveraged trade, realtime market and account streams, indicator-driven decisions, Safety Net, Treasure Mark, Tail Guard, and operator controls.

See [live Futures reconciliation](docs/futures-lifecycle.md) for deployment,
pending orders, external exits, PnL boundaries and the optional emergency stop.

#### Strategy Modes

- `strategy_mode: discrete`
  - minute-snapshot style evaluation
  - decisions are taken once per closed `small` candle
- `strategy_mode: realtime`
  - event-driven evaluation on `price_tick`, `candle_closed`, `indicator_snapshot`, and account/order events
  - used both in live mode and in realtime historical replay

#### Indicator Inputs

Strategy timing and strategy decision values are separated:
- `strategy_mode` decides **when** the strategy evaluates
- `indicator_inputs` decide **which indicator values** are used for the decision

Supported `indicator_inputs` keys:
- `ema`
- `rsi`
- `bb`
- `atr`

Supported modes:
- `closed` — use the last closed-candle indicator value
- `intrabar` — use the current intrabar/realtime indicator value

### Treasury / Spot

Treasury is the Spot portfolio and swing-management book. It tracks settled holdings separately from exchange balance snapshots, applies per-asset Target, Minimum Holding, and Trading Objective policies, and represents each SELL-origin swing as an independent Bargain.

The documented live baseline is:
- market check every `60s`
- Bargain signal levels `2% / 3% / 4% / 5%`
- accumulation BUY levels `10% / 15% / 20% / 30%`
- Bargain campaign stakes `10% / 20% / 30% / 40%`
- accumulation tranches `1% / 3% / 5% / 10%` of spendable cash
- Bargain Goal `5%` gross
- campaign capacity `50%`, with full deployment below `25%` remaining allowance
- at least `3%` cheaper accumulation entries inside a cycle; deeper levels are not cooldown-limited
- accumulation rearm after a `10%` recovery from the local low and `12h` with rolling change at or above `-5%`
- `24h` cooldown between the last fill of the previous cycle and the first fill after rearm
- at most `10` open Bargains per asset
- deep-loss relief after `15d` at or below `-25%`; aging gates at `30d / 60d / 90d`

The complete live behavior and accounting contract is documented in [docs/spot-treasury.md](docs/spot-treasury.md).

## Installation

### Python Stack

```bash
git clone https://github.com/vk0n/scrooge.git
cd scrooge

python -m venv scrooge-env
source scrooge-env/bin/activate
pip install -r requirements/full.txt
```

### Frontend

```bash
cd frontend
npm install
```

### Environment

Create `.env` with at least:

```env
BINANCE_API_KEY=your_api_key
BINANCE_API_SECRET=your_api_secret
SCROOGE_GUI_USERNAME=admin
SCROOGE_GUI_PASSWORD=strong_password_here
```

Optional machine-to-machine control token:

```env
SCROOGE_CONTROL_TOKEN=...
```

Optional push notifications:

```env
SCROOGE_PUSH_ENABLED=1
SCROOGE_PUSH_VAPID_SUBJECT=mailto:you@example.com
SCROOGE_PUSH_VAPID_PRIVATE_KEY=
SCROOGE_PUSH_VAPID_PUBLIC_KEY=
```

## Config Files

Live config:
- [config/live.yaml](config/live.yaml)

Auxiliary research configs:
- [config/backtest.yaml](config/backtest.yaml)
- [config/compare.yaml](config/compare.yaml)
- [config/param_grid.yaml](config/param_grid.yaml)

Treat checked-in configs as working presets:
- they are meant to be copied, edited, and compared
- they are not a promise that every checked-in file is the final production strategy preset
- the Futures live and backtest presets currently share the tuned realtime strategy profile:
  - `strategy_mode: realtime`
  - `indicator_inputs`: `ema=intrabar`, `rsi=closed`, `bb=closed`, `atr=intrabar`

The required `treasury` subtree contains the live Spot strategy rules. Treasury Rules in the UI strictly validate and replace only that subtree, create a backup, and require a bot restart. Fee estimation is an internal sizing assumption rather than an editable Treasury Rule; accounting uses confirmed Binance fills and native fee assets.

## Running Live Scrooge

### Live Runtime

One bot process runs the Office and Treasury live loops from the mounted live config. Office consumes realtime Futures events; Treasury refreshes Spot balances and rolling signals, then sends every eligible action through the authoritative Spot executor.

By default:
- `main.py` loads `config/live.yaml`
- `config/live.yaml` currently runs `strategy_mode: realtime`
- the checked-in live preset also uses the tuned realtime indicator-input mix:
  - `ema: intrabar`
  - `rsi: closed`
  - `bb: closed`
  - `atr: intrabar`

Run locally:

```bash
python main.py
```

Equivalent direct entry:

```bash
python -m bot.runtime
```

Default live artifacts:
- `runtime/scrooge.sqlite3`
- `runtime/event_history.jsonl`
- `runtime/market_events.jsonl`
- `runtime/chart_dataset.csv`

Runtime storage model:
- `scrooge.sqlite3` is the source of truth for runtime state, Futures history, Treasury accounting and policies, Spot orders and Bargains, and Ledger/UI log lines
- `event_history.jsonl` remains a replay/debug artifact mirrored alongside DB event records
- `market_events.jsonl` and `chart_dataset.csv` remain raw runtime artifacts

Runtime contract reference:
- `docs/runtime-storage.md`

Live runtime behavior:
- websocket-driven Futures market and user/account streams
- periodic Spot balance and rolling-signal refresh
- separate Office and Treasury strategy/accounting state
- canonical append-only event log
- Redis-backed control command queue
- push notifications via web push when configured

### Local control plane

API:

```bash
cd api
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Frontend:

```bash
cd frontend
npm run dev
```

Open:
- `http://localhost:3000`

Primary pages:
- `Office` → `/dashboard`
- `Treasury` → `/treasury`
- `Market Map` → `/chart`
- `Ledger` → `/logs`

The control plane provides:
- status and open-trade visibility
- Treasury overview, holdings, custody, asset policies, Bargains, and manual Spot execution
- config editing
- manual control commands
- live/polling updates
- charting from runtime/backtest artifacts
- push notification subscription management

Live chart indicators come from the snapshots evaluated by the trading engine.
SQLite stores the latest sample per minute plus exact entry-decision samples;
changing the chart candle interval does not recalculate EMA, RSI, or Bollinger Bands.
These records start accumulating after the updated bot starts. Legacy CSV indicators
fill the history before the first recorded decision in each chart window; recorded
decisions take precedence from that point onward. Missing indicators are not reconstructed
from Binance candles. Deploy the bot and API together to enable this data source.

## Maintenance

Run from the repository root with `ops/requirements.txt` installed, or use the
[standalone ops image](DEPLOY_DOCKER.md#one-shot-maintenance):

```bash
python -m ops check
python -m ops inspect treasury BTC
python -m ops inspect futures
python -m ops repair spot --help
docker compose pull ops
docker compose run --rm ops check
```

`check` reads the local SQLite database only. It reports SQLite quick-check results,
schema version, foreign key violations and unresolved Spot intents (uncertain,
accounting error or open duplicate). Historical Futures sync warnings are informational,
not proof of missing trades. Exit codes: 0 for no detected issues, 1 for findings,
2 for a command or database error. No live exchange balances or positions are checked.

`inspect treasury SYMBOL` lists local policies, open Bargains, the last ten asset
transactions and Spot intents needing review. Both commands accept a trailing
`--db-path PATH` to inspect an existing database without running migrations.

Spot repairs default to preview. They can query Binance for order details but do not
submit orders. The Compose `ops` service has no network or Binance credentials.
Only order lookups use `docker compose run --rm ops-binance ACTION ...` or, in a
source checkout, `python -m ops repair spot --use-bot-keys ACTION ...`. This grants
the running process the bot key's actual permissions. Local runs use the exported
`SCROOGE_DB_PATH` or `--db-path` for a custom database, not the project .env.
Start the updated live bot once to initialize the lock. Stop it before applying.
Review the preview and insert `--apply PREVIEW_ID` before ACTION on the same command.
An incompatible schema blocks repairs; ops never migrates it. A new repair makes
a SQLite backup under `ops-backups/` beside the database and records the result
in `event_history` in the same transaction as the repair. See the
[Spot reconciliation notes](docs/spot-treasury.md).

## Research Mode

Research mode is offline and auxiliary. It validates and tunes the two live strategies using isolated historical state; it does not submit live orders or replace the Office/Treasury runtime contract.

### Futures Backtests

Supported input modes:
- `build` - fetch candles, build a dataset and tape, then synthesize historical events
- `discrete_tape` - replay an existing `market_tape.jsonl`
- `market_event_stream` - replay an existing `market_events.jsonl`
- `agg_trade_stream` - construct realtime-style events from Binance Futures `aggTrades`

Run against `config/backtest.yaml`:

```bash
SCROOGE_CONFIG_PATH=config/backtest.yaml python main.py
```

Equivalent direct entry:

```bash
SCROOGE_CONFIG_PATH=config/backtest.yaml python -m bot.runtime
```

Backtest runs automatically isolate artifacts when `backtest_run_dir: auto`:
- `runtime/backtests/<run_id>/...`
- `runtime/backtests/latest`

The checked-in backtest preset mirrors the tuned realtime baseline:
- `strategy_mode: realtime`
- `backtest_input_mode: agg_trade_stream`
- `agg_trade_tick_interval: 5s`
- `indicator_inputs`: `ema=intrabar`, `rsi=closed`, `bb=closed`, `atr=intrabar`

Typical backtest artifacts:
- `scrooge.sqlite3`
- `event_history.jsonl`
- `market_tape.jsonl`
- `market_events.jsonl`
- `chart_dataset.csv`
- `replay_summary.json`
- `replay_trades.jsonl`
- `market_event_execution_summary.json`
- `market_event_execution_events.jsonl`
- `market_event_execution_fills.jsonl`
- `market_event_execution_trades.jsonl`
- `market_event_trade_alignment_summary.json`
- `market_event_trade_alignment_pairs.jsonl`

Backtest storage model:
- `scrooge.sqlite3` is the canonical store for replay state, trade history, balance history, and UI log lines inside the run directory
- `event_history.jsonl`, `market_events.jsonl`, and the replay/alignment artifacts remain file-based outputs

### Spot Treasury Backtests

The portfolio-level Spot research runner is separate from the Futures backtester and reuses the live Spot decision domain. See [docs/spot-backtesting.md](docs/spot-backtesting.md) for scenario export, deterministic replay semantics, parameter and regime sweeps, realism limits, and generated artifacts. Research presets are experiments and do not automatically define the live baseline.

### Historical aggTrades Replay

Example:

```yaml
backtest_input_mode: agg_trade_stream
strategy_mode: realtime
execution_mode: simulated
agg_trade_source: archive
agg_trade_tick_interval: 5s
```

Notes:
- `archive` is the main long-range source
- `rest` is mostly useful for short windows or the latest missing tail
- `agg_trade_tick_interval` supports `raw`, `1s`, `5s`, `15s`, `30s`, `60s`, ...
- raw archive data is cached under `data/agg_trades`
- archive cache is sharded per UTC day under `data/agg_trades/<symbol>/archive_daily`

### Compare Runs And Sieves

Run a compare matrix:

```bash
python -m backtest.compare
```

Compare runs:
- use `config/backtest.yaml` as a base
- apply scenario overrides
- store one artifact set per scenario under `runtime/compare/<run_id>/scenarios/`
- can run scenarios in parallel worker processes

Main compare artifacts:
- `compare_summary.json`
- `compare_runs.jsonl`
- `compare_table.md`
- `compare_stage_decisions.json`
- `compare_sieves_summary.json`
- `compare_sieves_table.md`

Current compare flow also supports multi-stage sieve screening:
- `month`
- `quarter`
- `half_year`

Candidates that fail an earlier stage are skipped for later stages.

#### Generate Large Candidate Matrices

```bash
python -m backtest.generate_compare_candidates \
  --compare-template config/compare.yaml \
  --scenario-template-name realtime-30d-5s-closed \
  --param-grid config/param_grid.yaml \
  --output /tmp/scrooge.compare.generated.yaml \
  --candidate-prefix candidate
```

This clones one scenario from `config/compare.yaml`, expands the parameter grid from `config/param_grid.yaml`, and writes a generated compare config you can run with:

```bash
SCROOGE_COMPARE_CONFIG_PATH=/tmp/scrooge.compare.generated.yaml python -m backtest.compare
```

### Optimization

Run optimizer:

```bash
python -m backtest.optimize
```

The optimizer reads:
- [config/param_grid.yaml](config/param_grid.yaml)

### Reporting

Backtests can emit unified run reports from [backtest/reporting.py](backtest/reporting.py).

When reporting is enabled, outputs are written alongside the run artifacts:
- `report.json`
- `report.html` when `enable_plot: true`

Current report surface includes:
- overview chart
- trade diagnostics
- monthly returns heatmap
- drawdown diagnostics
- Monte Carlo summary
- rolling-window distribution
- rolling-window timeline
- yearly breakdown
- collapsible trade history

## Docker / Compose

For the compose deploy model, live profile, backtest profile, runtime volumes, and update flow, see:
- [DEPLOY_DOCKER.md](DEPLOY_DOCKER.md)

API details:
- [api/README.md](api/README.md)

Frontend details:
- [frontend/README.md](frontend/README.md)

Live Treasury details:
- [docs/spot-treasury.md](docs/spot-treasury.md)
- [docs/runtime-storage.md](docs/runtime-storage.md)

Research details:
- [docs/spot-backtesting.md](docs/spot-backtesting.md)

## Current Architecture Summary

Scrooge live has two primary books:
- **Office / Futures** - realtime exchange events, indicator-driven decisions, leveraged execution, and active-trade supervision
- **Treasury / Spot** - DB-backed holdings, progressive campaigns, independent Bargains, custody, protected cash, and idempotent Target ratchets

Both live books use the same control plane, queued commands, runtime database, and Ledger while preserving separate strategy and accounting boundaries.

Research is a supporting mode around those live systems:
- Futures can replay stored or reconstructed `market_events.jsonl`; `5s` replay is used for tuning and `1s` for higher-fidelity validation
- Spot can replay the core Treasury domain over historical candles and run parameter or frozen-regime sweeps
- all research runs use isolated state and produce reports for validation; they never become a third live trading book

## Disclaimer

Scrooge is provided for educational and research purposes only.
Cryptocurrency trading involves substantial risk and may result in total capital loss.
Use this software at your own discretion.

## License

MIT License

## Philosophy of Scrooge

Scrooge is not human - and that's his greatest strength.
He does not hope, fear, hesitate, or overthink.
Where humans trade with emotion, Scrooge trades with mathematics.

He sees the market as a field of probabilities, not possibilities.
He doesn't chase euphoria or revenge after loss.
Every position is just data, every outcome a statistical event.

While traders battle psychology, Scrooge operates in logic.
He never over-leverages from greed, never panics on a red candle.
He acts only when signals align, exits only when math demands it.

Scrooge represents the elimination of emotion and the automation of discipline.
His only loyalty is to the algorithm - consistent, adaptive, and entirely emotionless.
