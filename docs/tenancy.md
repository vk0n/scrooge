# Workspace ownership

## Current boundary

The existing API, streams and trading process serve one owner. `SINGLE_OWNER`
identifies that installation only. The server binds browser sessions to it at
login. HTTP and control authentication return the verified scope; WebSocket
authorization checks it on each existing authorization pass. Basic credentials
and control tokens remain installation-wide. A different workspace session must
be rejected before any of these routes can touch the owner's data.

`core/tenancy.py` provides a PostgreSQL directory for SaaS development.
It is exercised in temporary test clusters only. No startup hook, public
provisioning endpoint, trading database migration or live account link exists.

## Parallel development and cutover

Keep personal releases on `main` and SaaS development on `saas` in separate
worktrees. Bring reviewed fixes from `main` into `saas` periodically. Keep
credentials, runtime volumes, queues and release images separate. Never run
the personal deployment workflow to test SaaS.

Moving the owner to SaaS is a separate data and execution migration. Before
cutover, rehearse importing a consistent offline SQLite snapshot into a named
workspace, preserving exchange IDs, inventory, balances, ledger history,
open Trades and Bargains, and frozen goals. Compare totals and outstanding
orders with the source and exchange. Stop the old writer before the final
snapshot, fence it during cutover, and explicitly authorize the new writer
only after reconciliation. Reconcile any post-cutover fills before rollback.

Defer this one-time DevOps procedure until cutover preparation. Use pgloader
to load an offline copy into isolated PostgreSQL staging, then reviewed SQL
transformations to populate a designated account. Keep staging inaccessible to
application roles and outside the production schemas. Preserve source IDs,
event order and original values for economic comparisons. Do not build a
general SQLite importer or expose an import route to tenants.

## PostgreSQL directory

Apply [001](../migrations/001_workspace_directory.sql) once to a fresh,
dedicated database as a migration owner with role creation permissions.
The migration creates cluster-wide group roles. Assign `scrooge_provision`
and `scrooge_directory` to separate unprivileged logins. Neither login may
own tables, bypass RLS, assume the other role or have administrative privileges.
The provisioning role can only insert workspace identities in this schema.

Directory operations set transaction-local owner and workspace IDs on an
exclusive idle connection. RLS adds a second check for missing query filters.
The application must authenticate the owner: the database login can set the
context, so these policies cannot contain a compromised application role.
Revoked slot IDs remain visible as metadata to the owning workspace in SQL;
the directory API only returns active slots. No exchange secrets are stored.

Run the integration tests as an unprivileged OS user with the test dependencies
installed and PostgreSQL 17 binaries available:

```sh
python -m pip install -r requirements/saas-test.txt
SCROOGE_TEST_PG_BIN="$(pg_config --bindir)" python -m unittest discover -s tests -p test_tenancy.py -v
```

Tests start an ephemeral cluster on a private Unix socket and run queries as
separate restricted logins. Without `SCROOGE_TEST_PG_BIN` they are skipped.
Require a run with all directory tests enabled before accepting SaaS changes.

## MT-2: isolated workspace preview

The test harness applies [002](../migrations/002_workspace_preview.sql) after
001, followed by the MT-3 book tables. It seeds synthetic records in PostgreSQL.
`api.workspace_preview.create_preview_app` builds a separate FastAPI app with
no trading routes, background workers, live data, or credential access.
Keep it off public ingress. The single-owner API never mounts it.

The trusted fixture uses `scrooge_session_issuer` to issue opaque 15-minute
sessions for two internal owners. Only token digests are stored. The fixture
places the tokens directly in independent client cookie jars. User-facing
login, MFA, cookie issuance and expired-session cleanup remain future work.
Use a dedicated `scrooge_preview` login for the app. RLS resolves the active
workspace and accounts from the transaction-local session digest. The only
write available to that login is deletion of its current session.

| Interface | Behavior |
| --- | --- |
| `GET /api/workspace` | Own workspace and active account slots. Counts reflect rows in the test database. |
| `GET /api/accounts/{account_id}` | Own active account, otherwise a generic 404. |
| `POST /api/auth/logout` | Exact origin required. Revoke session and expire cookie. |
| `/ws/workspace` | Exact origin and session required. Recheck before each snapshot, every five seconds or on `refresh`. |

Revoking an account removes it on refresh. Disabling a workspace, session
expiry or logout closes the stream at the next check. A response already in
flight can still arrive. The tests exercise FastAPI in process with real
PostgreSQL; they do not cover a browser, proxy or the live trading runtime.

## MT-3: account books

[003](../migrations/003_account_books.sql) creates the `books` schema.
`GET /api/accounts/{account_id}/books` returns a repeatable-read snapshot for
one active account. Other owners, revoked slots and unknown IDs return 404.
Money and quantities are decimal strings; timestamps are UTC. `limit` (1–100,
default 50) and `offset` apply independently to the two closed histories,
Spot orders and the ledger. Current exposure, holdings and totals always cover the whole account.
Separate requests may observe newer data.

- Office: contract summary, remaining positions, partial reductions, mark
  snapshots and closed history. Only settled Trades count toward net results.
- Treasury: asset policies, per-custody quantities and materialized Bargains.
  A settled asset leg matching the opening direction is required. The initial
  goal is recorded in percentage points and never recomputed on read.
- Ledger: signed settled movements keyed by account and transaction ID. Each
  execution has one asset and one quote leg with opposite signs, and optionally
  a separate fee debit. Use a canonical execution ID including the exchange
  market and fill identity. Post a fill atomically. Transfer rows have no
  execution ID. The database rejects updates and deletes of settled rows.
- `GET /api/preferences` reads workspace-wide report and notification flags.
  Null means no preference has been recorded.

The preview login only reads these tables. Tests use a separate fixture owner.
The security-invoker view requires PostgreSQL 15 or newer. RLS isolates owners;
explicit account predicates separate multiple accounts within one workspace.
There is no live writer yet. The preview models persisted decisions and
settlements. It has no worker leases, live account bindings or scheduler.
Do not cut over a live runtime using this schema alone.

### Treasury cost basis and protected cash

[004](../migrations/004_spot_accounting.sql) extends the account books. The
preview replays the complete ledger in `(executed_at, posting_seq)` order
inside the account snapshot. Staging transformations must preserve source order for
equal timestamps. This full replay is intended for validation on small datasets.

- External deposits use the total `entry_cost_usdt`. A missing non-stable
  deposit cost makes the stack basis unknown until depleted. Stable balances
  are valued at par. Buys use the USDT debit plus any separately posted USDT
  fee. Sales, withdrawals and custody moves remove proportional average cost.
  A custody move is one negative transfer with a destination; posting another
  credit would double count inventory. Only USDT-quoted executions are supported.
- `treasury.vault_reserve` reports stable balances across custody locations.
  Each open SELL Bargain commits its positive net quote proceeds after fees and
  buybacks. Total commitment is capped by the reserve. Accrued protection is
  capped by available cash to derive retained cash; the remainder is spendable.
  These figures do not establish exchange liquidity or permission to trade.
- Retention uses the objective, realized cash gain, PnL and rate recorded at
  settlement. A profitable `accumulate_cash` close with positive cash gain
  credits protection once. The current rate defaults to 40% and changes only
  future settlements. Manual credits and debits record actual signed amounts.
  Imported settlements still need comparison with historical fills. A future
  writer must serialize concurrent uses. The preview has no cash mutation routes.
- Inventory overdrafts, unsupported quotes or negative accrued protection
  return a generic 503 for the affected account. The tests compare sample
  results with the personal bot's accounting functions, not a production DB.

### Effective Cost and Inventory Recovery

[005](../migrations/005_spot_targets.sql) records account-local Target events.
`treasury.policies` exposes `effective_entry_cost`, `effective_cost_basis` and
`inventory_recovery` (outstanding gap, units restored by trades and units
restored by accumulation). These are per asset across custody locations.
Current holdings retain their separate weighted average acquisition cost.

- Replay events in `(applied_at, event_seq)` order, starting at zero. Explicitly
  link each eligible owner movement or accumulation to its settled asset leg.
  Exclude custody moves, internal quote movements and open Bargains. Policy
  changes and manual reductions preserve unit cost. Purchases include USDT fees.
- Each finalized Bargain needs a settlement event, including zero growth.
  The ledger supplies net asset and cash movements; the cash event supplies
  the frozen objective and realized cash for reconciliation. Capture the
  execution-weighted closing price for a shortfall. The migration must verify
  this price and the `strategy_sell` flag against source execution records.
- Strategy SELL losses increase the recovery gap. Subsequent strategy SELL
  gains and accumulation buys restore missing units first. Only surplus units
  can grow Target under the applicable objective. Never recalculate historical
  growth from the current policy.
- With no target history or an unlinked materialized close, the preview returns
  null target metrics. Inconsistent replay, settlement cash, or final policy
  quantities cause a generic 503. The migration still needs to verify source
  completeness, equal-time event ordering, and historical rounding.

**Migration discrepancy to reconcile:** The personal writer can omit the
ratchet for an `accumulate_asset` close whose entire gain repairs inventory.
The personal cost replay then assumes that gain grew Target. In the synthetic
test with 100 units, a two-unit deficit, a one-unit repair, then a two-unit
accumulation, the omitted event produces 2.34486815 USDT per unit. Explicit
100 → 100 recovery produces 239 / 101 = 2.36633663. Preserve the original
records and surface differences for review before migration. This is a
synthetic regression case; no owner data was examined.

### SELL buyback checkpoints

[006](../migrations/006_spot_buyback.sql) stores the latest observation and
the history of observed Goal changes per account and Bargain. The preview
returns `buyback` in open Bargains and closed history, or null if no checkpoint
exists. Checkpoint times are epoch milliseconds, prices and percentages are
decimal strings. `trigger` can be the Arm threshold when Goal is negative;
`execution_trigger` preserves the original profitable threshold in that case.
Neither field authorizes a trade.

`core.spot_checkpoint.observe_sell` is an offline fixture adapter. It locks
the Bargain, derives weighted entry and first SELL time from settled legs,
and calls the personal strategy's `advance` and `execution_trigger` functions
with Decimal inputs. It accepts open or partially closed SELLs with an explicit
initial Goal. After the 14-day static phase, supply consecutive minute closes
and the applicable daily directions. A missing direction pauses progress before
Arm; missing RV while Armed leaves the trigger unavailable and preserves Peak.
A first observation without prior state may start later, without invented
history. Once observation begins, gaps fail and stale retries return false.
Closure freezes the last checkpoint. Both tables enforce account RLS; the
preview has SELECT access only.

Tests use a disposable database administrator to seed synthetic data. Do not
grant that role to an application. A future writer needs a scoped identity,
validated market timestamps, fill reconciliation and atomic execution handling.
Importing an existing SQLite checkpoint requires its original Arm, Peak and
Goal history; starting a new observation cannot reconstruct missed prices.

### Spot order journal and Bargain posting

[007](../migrations/007_spot_orders.sql) handles synthetic USDT Bargain orders.
The preview exposes `treasury.orders` with status events and confirmed fills,
ordered by latest update. Exchange identifiers and raw responses are excluded.
The preview role can only read the journal. No order submission API, exchange
connection, queue consumer or execution role is installed.

1. An immutable intent starts at `previewed`. Append successive revisions,
   starting at 1, in timestamp order. After submission an uncertain outcome
   must be reconciled before accounting. The journal forbids resubmission of
   that intent. A terminal failure without fills leaves the ledger unchanged.
2. Insert individual fills and `fill_confirmed` in one transaction, fills
   first. Quantity and quote must match the terminal summary. Each trade and
   exchange order ID is unique within an account and symbol. A canceled order
   with confirmed fills can end as `partially_filled`.
3. `accounting_updated` posts signed asset, quote and optional fee movements
   and updates Bargain status in the same transaction. The fixture writer uses
   PostgreSQL READ COMMITTED and locks the account and Bargain. Invalid inventory
   rolls back the event and movements. An `accounting_error` revision can be
   recorded separately and retried against the same confirmed fills.
4. A closing fill reduces the remaining base inventory after base fees. An
   explicit terminal close may leave a shortfall. The final order status follows
   the exchange outcome independently of Bargain closure.

`treasury.reconciliation` counts unresolved submissions and missing cash
settlements across all pages. Either condition makes `vault_reserve.spendable`
null. For posted orders the settlement cash must equal net ledger USDT.
Legacy snapshots require independently verified settlement inputs. A future
execution service must reserve budgets before submission, isolate credentials and handle exchange
recovery. The fixture inventory check replays the entire Binance custody
history; its cost has not been evaluated on a live portfolio.

### Atomic settlement of confirmed Bargain orders

[008](../migrations/008_spot_settlement.sql) adds immutable Bargain terms and a
shared Target replay view. Record the objective and source before the first
order. The offline `core.spot_settlement.account_confirmed_order` adapter
requires those terms, a confirmed order and a complete fill journal. It never
infers the original objective from the current asset policy.

- At READ COMMITTED the adapter locks the intent and account. It posts each
  confirmed fill and records the order outcome. Partial buybacks leave the
  Bargain open until the inventory has been restored or a terminal close is
  explicitly requested.
- On closure the personal bot's FIFO calculation runs on Decimal inputs in
  execution order. The adapter checks net asset and quote movements against
  the ledger. It applies the cash retention rate in effect at closure, repairs
  inventory and records the Target transition, including zero growth.
- The order outcome, ledger, Bargain closure, cash and Target events commit
  together. A missing policy, inconsistent history or incomplete settlement
  aborts the transaction. Retrying a completed order returns false. Closed
  history exposes realized cash, PnL, retention and previous/next Target.
- Existing snapshots without frozen terms retain the separate reconciliation
  path. Do not retrofit terms from present-day settings. This adapter is for
  isolated synthetic tests only; it assumes trusted input and has no HTTP
  route, production database identity or exchange access.

### Office: Futures reductions and settlement

[009](../migrations/009_futures_execution.sql) preserves immutable entry
snapshots and adds account-scoped exit fills, marks and signed funding income.
Use `books.futures_positions` for current exposure, history and statistics.
The base `futures_trades` row alone cannot establish that a Trade is still open.
Legacy closed snapshots retain their recorded result; absent fee, funding and
leverage details remain null.

`core.futures_reconciliation.reconcile_exits` accepts synthetic USD-M one-way
data. Supply a complete window starting with the final opening fill, a signed
position snapshot with a millisecond timestamp and a verified exit reason.
The adapter checks the entry order and fill IDs, rejects truncated windows,
compares prior fills, and requires the remaining quantity, side and entry price
to agree. Nonzero commissions require USDT. The transaction locks the entry,
appends only new fills and records the optional mark. Replaying the same window
does not double count a reduction. Mark prices apply only to the observed
remaining size. `mark_at` identifies the observation time; there is no live
price feed or wall-clock freshness guarantee.

- Open `quantity` is the remaining size. `initial_quantity` preserves the entry
  size. Floating PnL uses the mark and remaining size, with the sign reversed
  for Shorts. Realized PnL sums the exchange-reported amounts from exit fills.
- Full closure moves the Trade to history. Its quantity and margin refer to
  the original entry, and the exit price is quantity-weighted. Net PnL deducts
  entry and exit commissions once. ROI and win statistics use this net value.
- Funding credits are positive, debits negative. `funding_usdt` sums recorded
  income events. `net_with_funding_usdt` is separate and remains null without
  funding records. Missing income history cannot establish funding completeness.
- This offline adapter assumes trusted entry snapshots and preverified order
  outcomes. Exchange order lookup, emergency stop management, liquidation
  detection and live authorization remain outside the preview.

### Account strategy settings

[010](../migrations/010_strategy_settings.sql) stores immutable pairs of Office
contract clauses and Treasury rules. `GET /api/accounts/{account_id}/settings`
returns the latest saved pair, its account-local `revision` and UTC `saved_at`.
Use `?revision=1` to retrieve a historical pair. A missing revision, an
unconfigured account and an inaccessible account all return 404. The preview
has no settings write route. Saved revisions do not establish which version
an execution process has loaded.

- `api.workspace_settings.save_settings` is an offline fixture adapter.
  Pass both complete documents and `expected_revision=0` for a new account.
  Concurrent saves serialize on the account. Stale writes raise
  `RevisionConflict`; identical normalized documents leave the revision intact.
- Validation uses the personal Office validator and Treasury strategy parser.
  Office receives only the editable contract, excluding process mode, starting
  balance and inactive RSI sizing thresholds. Treasury defaults are materialized
  on save. Cleanup, secret fields and unknown keys are rejected. Readers
  revalidate stored documents before returning them. Configuration numbers
  follow the personal editor's JSON types. No personal YAML fallback is used.
- `/books` reports the latest `settings_revision` and its Office summary.
  Accounts without revisions retain their legacy summary. Trades and Bargains
  can reference the revision used at entry; the reference stays frozen across
  subsequent saves. Legacy rows with unknown provenance retain null. Contract
  symbol and leverage must match a linked Futures entry.
- Holdings policies, cash retention and notification preferences remain in
  their existing tables. This migration does not change strategy algorithms,
  authorize trading or load configuration into a live process.

### Treasury campaign recovery

[011](../migrations/011_spot_campaigns.sql) stores one campaign checkpoint
per account and asset for the USDT preview. `treasury.campaigns` in `/books`
includes both the Bargain and accumulation ladders, independently of history
pagination. Only the fixture writer updates the checkpoint.

- `core.spot_campaigns.observe_campaign` uses the personal bot's rolling
  24-hour signal, campaign transitions and capacity calculation. It takes
  prices and timestamps, loads the account's latest saved strategy revision
  and ignores repeated or older observations. The fixture assumes that this
  revision has been loaded; production will need an explicit runtime handshake.
- SELL capacity uses settled inventory across custody locations and the
  Binance balance. A hold or settings revision preserves the existing budget.
  A change of side starts a new campaign. Accumulation has its own cycle,
  local low, completed level, last execution and recovery confirmation time.
- Supply `campaign_signal_at_ms` to `account_confirmed_order` for a linked
  strategy SELL. Posting and level completion then commit together. The
  consumed quantity is the actual fill, capped at the original capacity.
  A stale signal aborts posting; the confirmed order remains available for
  reconciliation. `complete_level` can also replay a posted strategy SELL
  or a settled accumulation Target event. Unique references prevent duplicate
  consumption even after a cycle resets.
- The offline caller supplies the association between a signal and its action.
  A live writer must persist this association before submission and reconcile
  pending actions before advancing signals. Exchange submission, balance
  checks and scheduling are outside this adapter.

Standalone Spot intents use a null `swing_id` in [007](../migrations/007_spot_orders.sql).
Manual orders can buy or sell. A standalone strategy order is an accumulation
buy. Neither can close a Bargain. `account_confirmed_order` posts each fill,
uses its net base quantity for a Target event and updates the policy in one
transaction. Accumulation repairs the outstanding inventory gap first.
Supply `campaign_signal_at_ms` to advance the accumulation level once at the
quantity-weighted fill price. Journal-linked fills cannot also complete a
level as individual Target events. Recreate disposable databases that used
the earlier, unpublished Bargain-only version of migration 007.

### Office position recovery

[012](../migrations/012_futures_management.sql) stores one strategy checkpoint
per Trade. `/books` includes `management` on open positions and closed Trades.
A null checkpoint means that entry protection has not been recorded. No
levels are inferred from the current contract.

1. `core.futures_management.initialize_management` records the original
   stop loss, take profit and estimated liquidation price. The fill journal
   remains authoritative for remaining size.
2. `restore_management` requires the entry anchor, cumulative exit fills and
   a matching position snapshot. An open position needs a mark newer than the
   last evaluated checkpoint. Freshness is relative to recorded observations;
   a future live adapter must also validate wall-clock age and venue identity.
   A confirmed flat returns no position to resume.
3. `save_decision` accepts the personal strategy engine's decision or a
   no-action tick. It checks the account, Trade, revision, latest mark time
   and remaining size. Long highs and Short lows survive partial reductions
   and reconnects. Only one competing decision can advance a revision.
4. An exit signal freezes further decisions while awaiting reconciliation.
   It does not send an order or create a fill. A confirmed exit preserves
   the last checkpoint in history. A rejected exit leaves the signal frozen
   for review; no replacement is submitted automatically.

The integration tests run the personal management functions with synthetic
ticks in backtest mode. The preview has read-only access and the offline
adapter has no execution client.

### MT-3 completion: order recovery and execution guard

[013](../migrations/013_futures_recovery.sql) and `core.futures_recovery` model
one-way USD-M market requests on synthetic accounts. The preview exposes
`office.guard` read-only. `live_execution_enabled` is always false.

- `remember_request` locks the active account, checks the position snapshot
  and reserves one pending slot. An entry requires a flat account, no open
  regular or algo orders, matching saved contract and no outstanding guard
  issues. Reduce-only exits must match the position and its remaining size.
- `recover_request` binds the venue order ID, tracks observed partial quantity
  and rejects stale or contradictory evidence. Pending requests block other
  position updates. A terminal result and its accounting commit together.
  Entry fills produce a weighted entry, fee total, last fill anchor and
  initial protection. Only aggregate entry data and the anchor are retained.
  Exit recovery checks the full anchored window. A terminal zero-fill entry
  requires a flat snapshot. Concurrent terminal retries post once.
- `remember_stop` rounds the initial SL toward the mark using the venue tick
  and checks liquidation distance. `verify_stop` checks identity, direction,
  trigger, mark-price mode, reduce-only status and exact remaining quantity.
  A missing or mismatched observation invalidates coverage. Closing a Trade
  with an outstanding stop requires terminal stop confirmation. External
  closures, liquidation, ADL and emergency exits block re-entry for review.
  There is no automatic review reset or stop replacement.

The MT-3 acceptance tests cover synthetic settlement, rollback, reconnects,
isolation and retries. A two-fill entry followed by partial and final exits
is compared with `bot.futures._settle` for size, weighted price, commissions,
gross and net PnL, margin and ROI. Historical economic parity remains a
separate cutover gate, including the Target discrepancy described above.

MT-4 must bind a worker to an account and a verified loaded settings revision,
fence competing workers, authenticate the source and age of observations,
and reconcile pending requests before scheduling decisions. The fixture
writer trusts the supplied account and synthetic evidence. A clear guard
alone cannot grant execution permission.

## Initial model

- One internal user ID owns one personal workspace containing Office and
  Treasury. The workspace is the tenant. Shared membership is out of scope.
- A workspace may have multiple account slots. Slots contain no credentials,
  balances, exchange identifiers or trading permissions. An account ID is
  meaningful only in its owning workspace. Existing book keys such as
  `manual_spot` are not tenant identifiers.
- The trusted identity service must supply a stable internal user ID after
  authentication. Never construct the owner scope from headers, a form, a
  username or a queue payload. `WorkspaceScope` is a value, not proof of identity.
- Use a dedicated directory connection per request. Each directory operation
  controls its transaction. Provisioning is internal. Only the authenticated owner
  may list, create or revoke their slots or disable their workspace. Sensitive
  actions require fresh authentication before any API exposes them.
- Missing, foreign, disabled and revoked accounts produce the same denial.
  Recheck access in a fresh transaction at execution time. A previous result
  cannot authorize a later command. Directory failure must block new exposure.
  Revoking a slot does not cancel orders or revoke keys at the exchange.

## Deployment target

Plan for a handful to a few dozen users on one initially single-node k3s
cluster, including Vault and development. This is a future deployment target.
The current Compose installation remains unchanged.

Proposed boundaries:

- Use `scrooge-prod`, `scrooge-dev` and `vault` namespaces. Keep workspace
  ownership independent of Kubernetes. Apply least-privilege RBAC, restricted
  pod security and default-deny network policies with explicit allowances.
  Verify enforcement. Limit development CPU, memory and ephemeral storage.
- Bind Vault roles to exact service accounts and namespaces. Separate dev and
  prod policies, secrets, databases, queue credentials and volumes. Test that
  dev cannot read production secrets, send live commands or mount live data.
  Use synthetic data and simulated execution in dev. Keep untrusted builds
  outside the cluster.
- Namespaces share the node, kernel and control plane. Node failure can stop
  both trading and Vault. Require exchange-side protection, independent alerts
  and tested off-cluster recovery. Revisit cluster separation before granting
  untrusted operators access or accepting stronger availability requirements.
- Keep workload definitions portable. Configure storage classes, service
  endpoints and identity bindings per environment. Rehearse restoring data and
  Vault into a clean cluster with execution disabled. Fence the old executor,
  reconcile positions and pending orders, then authorize a single writer per
  account. Verify rollback without concurrent trading before migrating to EKS.

## Release gates

1. Build an isolated read-only test path with two authenticated identities,
   separate trading stores and no live credentials. Verify HTTP and stream
   isolation, including logout, disabled workspaces and reconnects.
2. Scope caches, configuration, reports, exports, push devices and background
   jobs. Migrate the existing owner only through an explicit, backed-up mapping.
3. Require MFA, scoped machine identities, audited recovery, encrypted secrets
   and verified exchange ownership. Recheck permissions and command freshness
   in workers. Test revocation during execution and preservation of protective
   orders. Obtain independent security review before multi-user live trading.
