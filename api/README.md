# Scrooge Control API

FastAPI backend for Scrooge's two live systems: Office / Futures and Treasury / Spot. Market Map and Ledger are shared operator surfaces. The API reads canonical SQLite state, creates validated previews, and sends asynchronous execution/control commands through Redis; it does not submit exchange orders itself.

## Run Locally

Run from the repository root with Python 3.13. Export `SCROOGE_GUI_USERNAME`
and `SCROOGE_GUI_PASSWORD` in the API shell. For local HTTP only:

```bash
./scrooge-env/bin/python -m pip install -r api/requirements.txt
SCROOGE_REDIS_HOST=127.0.0.1 SCROOGE_SESSION_COOKIE_SECURE=0 \
  ./scrooge-env/bin/python -m uvicorn main:app --app-dir api --reload --port 8000
```

Use a dedicated development database. Writable access can apply migrations.

Default CORS origins are `http://localhost:3000` and `http://127.0.0.1:3000`. Override them with comma-separated `SCROOGE_GUI_CORS_ORIGINS`.

## Authentication

The live API remains single-owner. See [Workspace ownership](../docs/tenancy.md)
for the session boundary and requirements before introducing another user.
The [workspace preview](../docs/tenancy.md#mt-2-isolated-workspace-preview)
and [account books](../docs/tenancy.md#mt-3-account-books) use a separate
test-only application. Its read-only
[account settings](../docs/tenancy.md#account-strategy-settings) endpoint
returns paired Office and Treasury revisions without accessing personal YAML.

- Browser login exchanges the GUI credentials for a temporary `HttpOnly`, `Secure`, `SameSite=Strict` session cookie.
- Every protected `/api/*` endpoint accepts the browser session; HTTP Basic remains available for machine clients.
- WebSocket endpoints accept the browser session cookie or an HTTP Basic header during the handshake. Credentials in the URL are ignored.
- `/api/control/*` also accepts `X-Scrooge-Control-Token` for machine clients.

Configure `SCROOGE_GUI_USERNAME`, `SCROOGE_GUI_PASSWORD`, and optionally `SCROOGE_CONTROL_TOKEN`.
Sessions expire after `SCROOGE_SESSION_TTL_SECONDS` (12 hours by default) and are invalidated when the API restarts. Set `SCROOGE_SESSION_COOKIE_SECURE=0` only for local HTTP development.

## Daily Report

`GET /api/notifications/daily` returns the previous completed UTC day. Use
`?day=YYYY-MM-DD` for an earlier day. The endpoint requires the same login as
the terminal. It reads a single SQLite snapshot and never requests exchange data.
Office sums net PnL on trades closed during the day. Treasury compares the last
recorded valuations on consecutive UTC dates, including capital movements. These
are snapshot times, not guaranteed midnight prices. The HODL comparison shows
the change in strategy edge when both marks exclude manual results. Missing
comparisons remain unavailable. Alerts count recorded warnings and errors,
including stop losses; they do not indicate outstanding issues.

Compose enables `SCROOGE_DAILY_REPORT_ENABLED=1` on the API. Set it to `0` to
disable the morning push while retaining report access. Outside Compose it
defaults to off. At 08:00 Europe/Kyiv the API sends existing Web Push subscribers
the Treasury percentage, activity counts and alert count only. The notification
links to `/dashboard?daily=YYYY-MM-DD`. Delivery receipts in `daily_push.sqlite3`
beside the runtime DB use endpoint hashes. Failed attempts retry at five-minute
intervals during the 08:00 hour; a restart within that hour can catch up.
If the API misses that hour, the report remains accessible from the header.

## Treasury / Spot Safety

Manual Spot execution requires `SCROOGE_SPOT_EXECUTION_ENABLED=1` in both API and bot. The flow is preview, explicit confirmation, Redis delivery, bot-side state/policy/filter revalidation, idempotent Binance submission, confirmed fill, and atomic Treasury settlement. Automatic execution runs in the bot independently of the API flag and the Office pause.

Relevant settings:

- `SCROOGE_DB_PATH`
- `SCROOGE_CONFIG_PATH`
- `SCROOGE_SPOT_BALANCE_STALE_AFTER_SECONDS`
- `SCROOGE_SPOT_ORDER_PREVIEW_TTL_SECONDS`
- `SCROOGE_SPOT_ORDER_COMMAND_STALE_AFTER_SECONDS`
- `SCROOGE_TREASURY_TRANSFER_ENABLED`

An `uncertain` or `accounting_error` intent must be reconciled by Binance client order ID before a replacement is attempted.

## Endpoint Map

### Authentication

- `POST /api/auth/login` - exchange GUI credentials for a temporary browser session.
- `GET /api/auth/session` - validate the current browser session.
- `POST /api/auth/logout` - revoke the current browser session.

### Shared Runtime And History

- `GET /` and `GET /health`
- `GET /api/status` - includes directional estimates for realtime BTCUSDT; live margin and lot checks determine the final quantity.
- `GET /api/history/trades`
- `GET /api/history/summary`
- `GET /api/ledger` - optional `search` (literal substring) and `tone` (`open`, `neutral`, `positive`, `negative`) apply before cursor pagination and counting.
- `GET /api/chart` (Futures Market Map for the symbol configured in the bot)

### Treasury / Spot

- `GET /api/portfolio` - overview, holdings, reserve, exchange state, and recent entries.
- `POST /api/portfolio/transactions` - accounting deposit, withdrawal, adjustment, or manual entry.
- `POST /api/portfolio/transactions/{transaction_id}/status` - update an accounting entry's status.
- `POST /api/portfolio/custody-transfers` - move managed quantity between custody locations.
- `POST /api/portfolio/assets/{asset_symbol}/policy` - Target, Minimum Holding, and objective.
- `GET /api/portfolio/assets/{asset_symbol}/transactions` - accounting entries for one asset.
- `GET /api/portfolio/assets/{asset_symbol}/ledger` - unified transactions and Bargains for one asset.
- `GET /api/portfolio/bargains` - the same Bargain objects across the full Treasury. Optional `search` matches an asset or Bargain ID before pagination.
- `GET /api/portfolio/bargains/{swing_id}/map` - Spot Market Map for one Bargain; returns 404 when unavailable. `?history=true` adds observed Goal changes and Binance Spot candle closes from the first execution through the final fill or now. A failed history request sets `history_unavailable` and retains recorded events.
- `POST /api/portfolio/bargains/{swing_id}/close-preview` - preview a manual Bargain close.
- `POST /api/portfolio/cash-policy` - set future profitable-cash retention percentage.
- `POST /api/portfolio/cash-policy/release` - release Protected Cash.
- `POST /api/portfolio/cash-policy/transfer` - move cash between Protected and Spendable.
- `POST /api/portfolio/spot-orders/preview` - validate a manual Spot request.
- `POST /api/portfolio/fee-fuel/preview` - prepare a Spendable-funded BNB top-up using an explicit USDT budget.
- `GET /api/portfolio/spot-orders/{intent_id}` - inspect durable intent state.
- `POST /api/portfolio/spot-orders/{intent_id}/execute` - requires `CONFIRM_SPOT_ORDER`.
- `POST /api/portfolio/office-transfers` - optional confirmed Treasury/Futures USDT transfer.

Manual confirmed Binance BUY/SELL orders update asset quantity, USDT cash, and Target Holding. They are internal trades and do not count as external Invested Capital.

### Configuration

- `GET /api/config`
- `GET/POST /api/config/editable`
- `GET/POST /api/config/raw` (reloadable Futures contract only)
- `GET/POST /api/config/treasury-rules`

The two parchment endpoints return scoped YAML and a shared configuration
`revision`. POST with that revision, `preview: true` and either `values` or
`raw_text` to validate without writing. Submit the reviewed `raw_text` with
`preview: false` and the same revision to save. A stale revision returns 409.
Changes create a backup and report `restart_required`. Treasury Rules replace
only the `treasury` subtree. A separate restart reloads both sections without
changing whether Futures trading is paused. The runtime reports its loaded
revision in the command result.

### Office / Futures Control

- `POST /api/control/start`
- `POST /api/control/stop`
- `POST /api/control/restart`
- `POST /api/control/close-position`
- `POST /api/control/suggest-trade`
- `POST /api/control/update-sl`
- `POST /api/control/update-tp`
- `GET /api/control/commands/{command_id}`

Commands are asynchronous and require the live bot to be running.
Check the command result before retrying. `close-position`, `update-sl` and
`update-tp` require `?position_id=...` for the active position. Level edits
accept a JSON `value`; suggestions accept `side` (`buy` or `sell`).
`stop` pauses Futures entries only. `restart` reloads configuration without
resuming trading. A manual suggestion can resume paused Futures entries.

### Notifications And WebSocket

- `GET /api/notifications`
- `POST /api/notifications/subscribe`
- `POST /api/notifications/unsubscribe`
- `POST /api/notifications/test`
- `WS /ws/status`
- `WS /ws/ledger`

WebSocket payloads provide bot status and Ledger updates on separate channels; the frontend falls back to polling.

## Runtime Dependencies

The API needs the same mounted SQLite database and YAML config as the bot, plus the same Redis command namespace. The Futures chart uses the bot's local dataset (`SCROOGE_CHART_DATASET_PATH`, `SCROOGE_CHART_DATASET_MAX_CANDLES`) and recorded engine samples. See [Web Push configuration](../DEPLOY_DOCKER.md#prepare-env) for VAPID settings.

See [Runtime Storage](../docs/runtime-storage.md) and [Spot Treasury](../docs/spot-trading.md) for state ownership and business semantics.
