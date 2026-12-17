# Scrooge Docker Deploy

The primary deployment is the live control plane plus two trading books hosted by one bot process:
- **Office / Futures** - realtime Binance USD-M Futures trading
- **Treasury / Spot** - Spot monitoring, execution, and accounting

They share deployment infrastructure but keep separate strategy and accounting state. The optional `backtest` profile is an auxiliary one-shot research runner, not a third live service.

Scrooge uses Docker Compose profiles for:
- control plane only
- both live books through the `live` profile
- auxiliary one-shot research through the `backtest` profile
- on-demand diagnostics and repairs through the `ops` profile

The stack consists of:
- `redis` — command queue and command status storage
- `api` — FastAPI control plane backend
- `frontend` — Next.js control plane UI
- `proxy` — nginx public entrypoint
- `bot` — live trading runtime (`profile: live`)
- `backtest` — auxiliary one-shot research runner (`profile: backtest`)
- `watchtower` — optional auto-update service (`profile: watchtower`)

Persistent runtime state lives in the `scrooge_runtime` Docker volume.

For local stand/debug work, you can switch `/runtime` to a bind mount with
`docker-compose.stand.yml`.

## Config Files

Main mounted configs:
- `config/live.yaml -> /runtime/config.yaml`
- `config/backtest.yaml -> /runtime/config.backtest.yaml`

`config/live.yaml` contains both the Futures contract and the required `treasury` strategy subtree. The API mounts the same file read/write so Treasury Rules can create a backup and replace only that subtree. The bot mount is read-only and sees the change after restart.

## Prepare `.env`

```bash
cp .env.example .env
```

At minimum set:

```env
BINANCE_API_KEY=...
BINANCE_API_SECRET=...
SCROOGE_GUI_USERNAME=admin
SCROOGE_GUI_PASSWORD=strong_password_here
SCROOGE_SESSION_COOKIE_SECURE=1
```

The browser exchanges these credentials once for a temporary server-side session. The production cookie is `HttpOnly`, `Secure`, and `SameSite=Strict`; the password is not stored in browser storage or placed in WebSocket URLs. Optional session and brute-force controls:

```env
SCROOGE_SESSION_TTL_SECONDS=43200
SCROOGE_AUTH_FAILURE_WINDOW_SECONDS=300
SCROOGE_AUTH_MAX_FAILURES=5
SCROOGE_AUTH_LOCKOUT_SECONDS=900
SCROOGE_AUTH_MAX_ACTIVE_SESSIONS=32
```

Set `SCROOGE_SESSION_COOKIE_SECURE=0` only for local HTTP development. Changing `SCROOGE_GUI_PASSWORD` requires recreating the API container and invalidates all active browser sessions.

Optional control token:

```env
SCROOGE_CONTROL_TOKEN=...
```

Real Spot execution remains off unless both API and bot receive:

```env
SCROOGE_SPOT_EXECUTION_ENABLED=1
```

Use a Binance key with Spot trading permission and without withdrawal permission. `SCROOGE_TREASURY_TRANSFER_ENABLED=1` separately enables confirmed internal USDT transfers between Treasury Spot and the USD-M Futures Office.

Optional image refs for registry deploys:

```env
SCROOGE_BOT_IMAGE=vk0n/scrooge-bot:latest
SCROOGE_OPS_IMAGE=vk0n/scrooge-ops:latest
SCROOGE_BACKTEST_IMAGE=vk0n/scrooge-backtest:latest
SCROOGE_API_IMAGE=vk0n/scrooge-api:latest
SCROOGE_FRONTEND_IMAGE=vk0n/scrooge-frontend:latest
SCROOGE_PROXY_IMAGE=nginx:1.27-alpine
```

Optional push notifications:

```env
SCROOGE_PUSH_ENABLED=1
SCROOGE_PUSH_VAPID_SUBJECT=mailto:you@example.com
SCROOGE_PUSH_VAPID_PRIVATE_KEY=
SCROOGE_PUSH_VAPID_PUBLIC_KEY=
```

These variables are supported by the API/runtime code, but if you use plain Compose you should pass them into the `api` and `bot` services through an override file or explicit `environment:` entries.

Optional Watchtower:

```env
SCROOGE_WATCHTOWER_SCOPE=scrooge
SCROOGE_WATCHTOWER_POLL_INTERVAL=300
SCROOGE_WATCHTOWER_HTTP_API_TOKEN=
```

If your registry requires auth:

```bash
docker login
```

## Run Modes

Control plane only:

```bash
docker compose up -d --build
```

Local stand/debug with bind-mounted `./runtime`:

```bash
docker compose -f docker-compose.yml -f docker-compose.stand.yml up -d --build
```

Control plane + Watchtower:

```bash
docker compose --profile watchtower up -d
```

Control plane + live bot:

```bash
docker compose --profile live up -d --build
```

Control plane + live bot with bind-mounted `./runtime`:

```bash
docker compose -f docker-compose.yml -f docker-compose.stand.yml --profile live up -d --build
```

Control plane + live bot + Watchtower:

```bash
docker compose --profile live --profile watchtower up -d
```

One-shot backtest:

```bash
docker compose --profile backtest run --rm backtest
```

Open UI:

```text
http://<host>:3000
```

## One-shot maintenance

Install the updated Compose file once in the existing project directory. Use the
same project name and volume as the live stack. Do not recreate the stack to run ops.
Changes confined to `ops/` publish only `scrooge-ops`. The service has no dependencies,
does not run at normal startup and is excluded from Watchtower.

```bash
docker compose pull ops
docker compose run --rm ops check
docker compose run --rm ops inspect treasury BTC
docker compose run --rm ops repair spot --help
```

On a source checkout, `docker compose build ops` can replace the pull. For the
local stand, include `-f docker-compose.yml -f docker-compose.stand.yml` in every
Compose invocation so ops sees the same bind mount as the bot.

Checks and inspection use SQLite read-only while the bot is running. The default
`ops` service has no network or Binance credentials. Use `ops repair spot` for
`register-duplicate-buy` and operator-confirmed adoption. Only for order verification,
explicitly run `ops-binance` (same image, separate profile). It supplies the existing
`BINANCE_API_KEY` and `BINANCE_API_SECRET` to that container. The CLI queries orders
and fills only, but the keys **retain their trading permissions**. Use a trusted
image, preferably pinned by digest. Never pass secrets as CLI arguments.

Before the first repair, deploy and start the updated bot once. It holds an exclusive
file lock beside the live DB. Do not remove or manually create the `.bot.lock` file.
An old bot does not honor this lock; never mix old bots with this ops version.
Stop the bot, avoid manual changes, and preview the desired operation, for example:

```bash
docker compose stop bot
docker compose run --rm ops-binance register-corrective-sell --intent-id ID --order-id SELL_ID
```

Check the account, pair, order IDs, fees and amounts. On the same command, insert
`--apply PREVIEW_ID` immediately before the action, replacing PREVIEW_ID with the
returned `preview_id`. This is a plan fingerprint, not an authentication secret.
A missing lock file, busy lock, order already booked elsewhere, or changed plan
blocks new writes. Use the same image and database for preview and apply.
Inspect the result and run `docker compose run --rm ops check` again before
`docker compose start bot`. If the bot is already stopped and something fails,
review the error before retrying; do not submit a replacement trade.
If the schema differs, select a matching `SCROOGE_OPS_IMAGE` tag; do not migrate
the live DB from ops.

Apply holds a SQLite writer reservation while making a consistent full database
backup in `/runtime/ops-backups/` and recording the repair. Other writers can
wait during this step. Allow space for the full DB plus working space. The JSON
result includes the backup path and repair ID. Backups are not automatically
pruned; archive or remove old copies after verification. This is not a replacement
for off-host backups. Successful changes are logged as `ops_repair_applied`
in `event_history`. A failed audit write rolls back the repair.

## Updating

### Build on host

```bash
docker compose --profile live up -d --build --force-recreate
```

### Pull from registry

```bash
docker compose --profile live pull
docker compose --profile live up -d --force-recreate
```

If you also run Watchtower:

```bash
docker compose --profile live --profile watchtower pull
docker compose --profile live --profile watchtower up -d --force-recreate
```

Notes:
- `--force-recreate` recreates containers from already-present images
- it does not fetch new remote images by itself
- for registry deploys, `pull` first

## Live Runtime Notes

Compose mounts [config/live.yaml](config/live.yaml) into the bot and API runtime volume.

Current live runtime is:
- websocket-driven for market data
- websocket-driven for user/account updates
- event-driven when `strategy_mode: realtime`
- command-driven via Redis queue for control actions
- polling Binance Spot balances and rolling ticker signals on configured intervals
- settling Futures and Treasury state into the same SQLite database through separate domain tables

Important:
- `config/live.yaml` is currently the main source of truth for live `strategy_mode`
- the Compose env var `SCROOGE_STRATEGY_MODE` is still available as an override, but if `strategy_mode` is set in the YAML config, the YAML value wins
- the `treasury` subtree is strict and complete; missing or unknown fields fail validation instead of silently using a partial contract
- changing Treasury Rules requires a bot restart; the API response and UI state report this explicitly
- the documented Spot baseline is in [docs/spot-treasury.md](docs/spot-treasury.md); always inspect the mounted production YAML before restart

Useful live env knobs:

```env
SCROOGE_MARKET_STREAM_ENABLED=1
SCROOGE_MARKET_STREAM_PERSIST_INTERVAL_SECONDS=1
SCROOGE_MARKET_STREAM_SETTLE_SECONDS=1.5
SCROOGE_MARKET_EVENT_STREAM_ENABLED=1
SCROOGE_MARKET_EVENT_STREAM_FILE=/runtime/market_events.jsonl
SCROOGE_USER_STREAM_ENABLED=1
SCROOGE_USER_STREAM_KEEPALIVE_SECONDS=1800
SCROOGE_USER_STREAM_RECONNECT_SECONDS=5
SCROOGE_USER_STREAM_STALE_AFTER_SECONDS=120
SCROOGE_FUTURES_REST_BASE_URL=https://fapi.binance.com
SCROOGE_FUTURES_PRIVATE_WS_BASE_URL=wss://fstream.binance.com/private
SCROOGE_FUTURES_MARKET_WS_STREAM_URL=wss://fstream.binance.com/market/stream
SCROOGE_USER_STREAM_EVENTS=ACCOUNT_UPDATE,ORDER_TRADE_UPDATE
SCROOGE_RUNTIME_MODE=live
SCROOGE_STRATEGY_MODE=realtime
SCROOGE_DEBUG_STRATEGY_TICKS=0
SCROOGE_LIVE_POLL_SECONDS=60
SCROOGE_SPOT_BALANCE_REFRESH_SECONDS=60
SCROOGE_SPOT_BALANCE_STALE_AFTER_SECONDS=180
SCROOGE_SPOT_EXECUTION_ENABLED=0
SCROOGE_TREASURY_TRANSFER_ENABLED=0
```

Behavior:
- market sockets drive price ticks and candle-close updates
- user stream drives balance, position, and order updates
- if user-stream cache goes stale, the bot falls back to REST reads until freshness is restored

## Runtime Artifacts

Live services write into `/runtime`:
- `scrooge.sqlite3`
- `event_history.jsonl`
- `market_events.jsonl`
- `chart_dataset.csv`
- `push_subscriptions.json`
- generated VAPID key files when push is enabled and keys are not pre-supplied

Notes:
- `scrooge.sqlite3` is the source of truth for Futures runtime state and all Treasury accounting, policies, orders, Bargains, campaigns, snapshots, and Ledger/UI lines
- `event_history.jsonl` remains a replay/debug event artifact mirrored alongside DB records
- `market_events.jsonl` carries both market and account/execution events
- runtime artifacts survive normal upgrades as long as the `scrooge_runtime` volume is preserved
- back up the database and mounted config together before schema or strategy-contract changes

## Backtest Artifacts

Backtest runs write into:
- `/runtime/backtests/<run_id>/...`
- symlink `/runtime/backtests/latest`

If host export is enabled:
- set `export_artifacts_to_host: true` in [config/backtest.yaml](config/backtest.yaml)
- host bind target comes from:
  - `SCROOGE_HOST_BACKTEST_ARTIFACTS_DIR=./backtest_artifacts`

Exported output appears in:
- `./backtest_artifacts/<run_id>/...`
- symlink `./backtest_artifacts/latest`

Typical run artifacts:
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
- `report.json`
- `report.html` when `enable_plot: true`

Notes:
- `scrooge.sqlite3` is the canonical backtest store for replay state, trade history, balance history, and UI log lines
- `market_event_execution_summary.json` summarizes the active execution path
- `market_event_trade_alignment_summary.json` compares strategy trades to observed execution trades
- `report.json` is the machine-readable summary
- `report.html` is the unified human-readable report page

Backtest input modes:
- `build`
- `discrete_tape`
- `market_event_stream`
- `agg_trade_stream`

`agg_trade_stream` notes:
- historical Binance `aggTrades` are cached under `data/agg_trades`
- archive cache is sharded per UTC day under `data/agg_trades/<symbol>/archive_daily`
- overlapping windows reuse the same raw day files

## Control Behavior

`/api/control/*` commands are queued through Redis and executed asynchronously by the bot.

Important:
- commands are processed only when the `bot` service is running with `--profile live`
- `start` = resume trading
- `stop` = pause trading
- `restart` = resume trading + reload config
- `close-position` = close active position
- `suggest-trade` = queue a manual buy/sell suggestion
- `update-sl` / `update-tp` = update active levels

## Stop / Cleanup

Stop the stack:

```bash
docker compose down
```

Stop and remove the runtime volume:

```bash
docker compose down -v
```

Use `down -v` only if you intentionally want to wipe `/runtime`.

Removing the volume deletes the canonical Treasury ledger as well as Futures history. It is not a routine redeploy step.
