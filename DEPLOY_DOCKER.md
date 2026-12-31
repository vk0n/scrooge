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
- `ops` / `ops-binance` — offline diagnostics and separately authorized exchange checks

Live state lives in `scrooge_runtime`. The optional backtest uses its own
`scrooge_research` volume and `research` network. It can download public market
data without Redis or exchange credentials. Keep research off the live host.

For local stand/debug work, `docker-compose.stand.yml` binds `./runtime` for
live services and `./backtest_runtime` for research. Keep the host export
directory separate from live storage. Existing runs and caches in the previous
volume are not moved or deleted. Copy only reviewed historical inputs if needed.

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

For manual Spot execution, both API and bot must receive:

```env
SCROOGE_SPOT_EXECUTION_ENABLED=1
```

The bot can run automatic Spot trades independently of the API. Keep
`SCROOGE_SPOT_EXECUTION_ENABLED=0` in both services during a staged upgrade.
This does **not** pause Futures. Use a Binance key with Spot trading permission
and without withdrawal permission. `SCROOGE_TREASURY_TRANSFER_ENABLED=1`
separately enables confirmed transfers between Spot and USD-M Futures.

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

The proxy publishes HTTP on port 3000. Use an HTTPS reverse proxy in production
and restrict direct access to the HTTP port. For local HTTP development only,
use `http://localhost:3000` with `SCROOGE_SESSION_COOKIE_SECURE=0`.

With Cloudflare Tunnel, keep secure cookies enabled and configure the browser
origin as the public HTTPS URL. Restrict direct access to the origin separately:
for a host-based connector use a loopback-only proxy binding; for a containerized
connector on the same private network, route to the proxy service without a
public host port. Verify the connector path before changing bindings. The
tunnel does not replace application authentication.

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
docker stop --signal SIGINT --timeout 60 scrooge-bot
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

## Backup and migration

Use the same project name, Compose files and runtime volume throughout.
Review the effective mounts: the API uses `/runtime/scrooge.sqlite3` and
`/runtime/config.yaml`. Changing the bot's paths alone can split the services.
Keep the old image digests and configuration for recovery. A push to `main`
can publish changed images as `latest`; suspend Watchtower before publishing
or pulling a coordinated upgrade.

1. Rehearse the migration on a private copy first. For the final cutover,
   pause Futures entries, confirm the command result and verify the exchange.
   Prefer a flat account with no pending orders. Never change symbol or
   leverage while a trade or reconciliation is active. Existing Spot Bargains
   can carry over; check for unresolved intents. Freeze operator writes.
2. Stop Watchtower if enabled. Stop the bot and API before the final backup.
   Docker normally sends SIGTERM; the current bot registers its save handler
   for SIGINT. Allow time for shutdown and check logs and exchange state.

```bash
docker compose --profile watchtower stop watchtower  # if enabled
docker stop --signal SIGINT --timeout 60 scrooge-bot
docker compose stop api
```

3. From the Compose directory, use the offline ops image and SQLite Backup
   API. This example uses the default mounts, needs space for a full copy
   and writes sensitive files outside the checkout. It can also produce an
   earlier rehearsal snapshot while the bot runs; avoid concurrent YAML edits.

```bash
(
set -eu
umask 077
backup=$(mktemp -d "$HOME/scrooge-backup.XXXXXXXX")
cp config/live.yaml "$backup/live.yaml"
docker compose run --rm --no-deps -T -v "$backup:/backup" --entrypoint python ops - <<'PY'
import os, sqlite3
from contextlib import closing
from pathlib import Path

uri = Path(os.environ["SCROOGE_DB_PATH"]).resolve().as_uri() + "?mode=ro"
with closing(sqlite3.connect(uri, uri=True)) as src, \
     closing(sqlite3.connect("/backup/scrooge.sqlite3")) as dst:
    src.backup(dst)
    if dst.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise SystemExit("Backup failed integrity check")
    if dst.execute("PRAGMA foreign_key_check").fetchone():
        raise SystemExit("Backup has foreign key violations")
    print("Schema:", dst.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0])
PY
echo "Verified backup: $backup"
)
```

4. Keep an off-host copy. On an isolated checkout of the candidate release
   with Python dependencies installed, export `BACKUP_DIR` pointing to the copied directory.
   Test bootstrap twice on a disposable file. Never point this rehearsal at
   live storage.

```bash
./scrooge-env/bin/python -B - <<'PY'
import os, shutil, sqlite3, tempfile
from contextlib import closing
from pathlib import Path
from core.runtime_db import RUNTIME_DB_SCHEMA_VERSION, bootstrap_runtime_db

with tempfile.TemporaryDirectory() as tmp:
    db = Path(tmp) / "test.sqlite3"
    shutil.copyfile(Path(os.environ["BACKUP_DIR"]) / "scrooge.sqlite3", db)
    for _ in range(2):
        bootstrap_runtime_db(db)
        with closing(sqlite3.connect(db)) as conn:
            assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            assert not conn.execute("PRAGMA foreign_key_check").fetchone()
            assert conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == RUNTIME_DB_SCHEMA_VERSION
            print(conn.execute("SELECT asset_symbol, SUM(deficit-restored) FROM spot_inventory_recovery GROUP BY asset_symbol").fetchall())
PY
```

5. Compare positions, confirmed fills, materialized open Bargains, Committed
   cash, Targets and recovery entries with the original snapshot. See the
   [storage contract](docs/runtime-storage.md#bootstrap-and-migration).
   Upgrade the bot, API and frontend together. Confirm the saved Futures pause
   and disable Spot execution before starting. Verify the loaded configuration,
   schema, exchange reconciliation and daily readings before enabling execution.
   Legacy Bargains retain their sale age and may qualify on the first cycle.

If checks fail, keep writers stopped. Restore the matching database, YAML and
images together in a clean runtime location, without stale SQLite WAL or SHM
files. Reconcile any exchange activity since the backup before resuming.
Never roll back only the image against a newer schema.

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

If you also run Watchtower, restart it only after validating the upgraded
services and confirming the selected image tags are safe to track:

```bash
docker compose --profile watchtower up -d --no-deps watchtower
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
- BTCUSDT realtime Futures entries, manual and automatic, use daily Confidence by default. No additional YAML key is required. Check `futures_daily_regime` in the bot logs.
- See [Futures sizing and reconciliation](docs/futures-lifecycle.md#realtime-btcusdt-sizing) for vote thresholds, manual conflict handling, margin limits and the optional exchange stop.
- The background worker needs public Binance Spot `/api/v3/time` and `/api/v3/klines`. If the snapshot is unavailable or stale, automatic entries pause and manual suggestions use 50%. Retries occur after 60 seconds. Exchange filters and risk checks remain in force.
- the Compose env var `SCROOGE_STRATEGY_MODE` is still available as an override, but if `strategy_mode` is set in the YAML config, the YAML value wins
- the `treasury` subtree rejects missing required fields and unknown keys; optional legacy `waiter_cleanup` is validated and ignored
- changing Treasury Rules requires a bot restart; the API response and UI state report this explicitly
- the documented Spot baseline is in [docs/spot-trading.md](docs/spot-trading.md); always inspect the mounted production YAML before restart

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
- `start` = resume Futures entries subject to reconciliation checks
- `stop` = pause Futures entries and clear a pending suggestion; existing position management and Spot continue
- `restart` = reload both contracts and preserve the Futures pause state
- `close-position` = request closure of the identified position; **Close the Floor** also requests a pause
- `suggest-trade` = queue a manual buy/sell suggestion; acceptance can resume Futures entries
- `update-sl` / `update-tp` = update active levels; these and `close-position` require `position_id`

## Stop / Cleanup

Stop the live stack after reviewing exposure and stopping the bot with
SIGINT as described above. Include any other active profiles:

```bash
docker compose --profile live --profile watchtower down
```

**Never use `down -v` during an upgrade.** Removing the named volume deletes
the canonical Treasury ledger and Futures history. The stand override uses
a host directory with a separate lifecycle.
