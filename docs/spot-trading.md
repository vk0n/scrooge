# Spot Treasury Contract

This document defines the intended live behavior of Scrooge Treasury. Code and persisted state remain authoritative for an individual execution; this is the human-readable operating contract.

## Domain Model

- A **Holding** is the settled Treasury quantity and cost basis for one asset.
- A **Policy** gives an asset its Target Holding, Minimum Holding, and Trading Objective.
- A **Campaign** tracks the currently active rolling-24-hour direction and which signal levels have been consumed.
- A **Bargain** is one independent SELL-origin Spot swing with its own opening fills, committed proceeds, close fills, fees, objective, and PnL.
- **Vault Reserve** is managed USDT. It is split into Spendable, Protected, and Committed cash.
- **Custody** records whether managed inventory is Unassigned, on Binance, or in Cold Storage.

Portfolio entries and exchange balances answer different questions. Settled Treasury entries define ownership, cost basis, and capital flows. Binance snapshots constrain what can actually be traded at that moment.

## Baseline Rules

| Clause | Baseline |
| --- | --- |
| Market bell | inspect each managed Spot market every `60s` |
| Bargain signal ladder | L1-L4 at absolute rolling moves of `2% / 3% / 4% / 5%` |
| Accumulation BUY ladder | L1-L4 at rolling drops of `10% / 15% / 20% / 30%` |
| SELL base stakes | `10% / 20% / 30% / 40%` of frozen campaign capacity before daily sizing |
| Asset campaign stakes | `1% / 3% / 5% / 10%` of Spendable Vault Reserve |
| Initial Goal | Pure RV: `clamp(1.5 × RV20, 3%, 10%)` gross for fourteen full days from the sale |
| Campaign capacity | freeze `50%` of current custody-sellable Binance inventory |
| Full deployment | freeze all remaining custody-sellable inventory when at most `25%` of policy allowance remains |
| Bargain capacity | pause new sales at five open Bargains when BTC trend and asset direction are both Up; otherwise use sellable inventory |

The baseline belongs in the required `treasury` YAML subtree. `GET/POST /api/config/treasury-rules` reads and replaces only that subtree after strict validation. A config write requires a bot configuration reload. The live loader validates legacy `waiter_cleanup` settings and discards them. Deep Loss, Aging and Capacity Cleanup do not trigger live exits. The five-Bargain limit uses BTC EMA50 and asset directional ADX14; it never closes an existing Bargain.

## Signal, Bargain Campaigns, And Accumulation Rearm

The signal is the percentage move from an approximately 24-hour-old reference price to the current price. It is rolling and independent of UTC midnight. `levels_pct` controls Bargain signals, while optional `accumulation_levels_pct` controls standalone `accumulate_asset` BUY deployments. When omitted, accumulation inherits `levels_pct` for backward compatibility.

- A move smaller than the applicable L1 is `HOLD`.
- A positive qualifying move uses the Bargain ladder and is a `SELL` opportunity.
- A negative qualifying move uses the Bargain ladder and is a `BUY` campaign signal for every policy.
- Reserve accumulation independently uses `accumulation_levels_pct` on negative rolling moves and does not replace or consume Bargain campaign levels.
- Treasury calculates its own daily sizing from Binance Spot prices.

### Daily SELL sizing

BTC EMA50 supplies the global trend. ER20, directional ADX14 and RV20 are
local to the asset. Spot has no combined Confidence score. Every matching
rule multiplies the opening tranche, including skipped levels. No extra
multiplier cap or YAML selection applies.

| Multiplier | Each condition applies independently |
| --- | --- |
| ×2 | Asset RV20 > 4%; asset ADX14 in [25, 30]; signed asset ER20 < −0.5; BTC Down / Efficiency Up / ADX Mixed |
| ×0.5 | Asset RV20 < 4%; BTC close ≥15% above EMA50; asset ADX14 < 15; signed asset ER20 ≥0.5; BTC Up / Efficiency Down / ADX Mixed |

Only the last completed UTC day is eligible. RV20 uses the population standard deviation of 20 daily log returns in percent. Signed ER20 divides net price movement by absolute travel. BTC direction requires agreement between close vs EMA50 and the five-day EMA slope. Asset Efficiency needs |ER20| ≥0.3; ADX direction needs ADX14 ≥25 and follows DI. Other valid directions are Mixed. Missing inputs skip the affected rules, including during background refresh at startup. No stale values carry forward.

After a SELL passes preflight, include any remaining immediately sellable inventory too small for its own valid opening and Goal buyback, subject to campaign capacity, quantity steps and exchange checks. A subminimum initial order stays deferred. This sizing only affects sales.

Each asset has a durable directional Bargain campaign. Repeated polls at an already-consumed Bargain level do not act again. Reaching a new level applies the cumulative allocation for every newly crossed level without creating synthetic intermediate actions. `HOLD` preserves campaign state, while an actionable opposite direction starts a new campaign.

Executed levels are price-progressive within their own mechanisms. After the first SELL opening, a higher Bargain SELL level may open only above the previous level's confirmed average fill price. Reserve accumulation uses an independent four-level ladder and requires each later fill to be at least the configured percentage cheaper than the previous confirmed fill. Deeper levels in the same decline are not cooldown-limited, so all four levels may execute within one day. Live execution uses a fill-or-kill limit at the first valid Binance tick on the improving side, so a rejected order leaves only its own mechanism's level unconsumed. A direct jump executes once with the cumulative missing-level allocation. Bargain BUY signals remain campaign-only and never place reserve-accumulation orders themselves.

The accumulation ladder rearms only after price has recovered by the configured percentage from the cycle's local low and the rolling 24-hour signal has remained above its recovery threshold for the full confirmation window. The intercycle cooldown applies only to the first fill after rearm; it never blocks a deeper level in the active ladder. The live baseline is a `10%` recovery, rolling change at or above `-5%` for `12h`, a `24h` intercycle cooldown, and a `3%` minimum improvement between fills.

A SELL campaign freezes its capacity from inventory that is both policy-sellable and recorded in Binance custody. Cold Storage contributes to total ownership and Protected Floor economics, but never enlarges automated campaign capacity. Later Target, Minimum Holding, or custody changes affect future campaigns, not the frozen budget of the active one. Actual execution remains capped by the current Protected Floor, verified Binance free balance, and venue filters.

## Objectives

Every non-USDT policy has one of two objectives:

### Accumulate Cash

A SELL opportunity opens a Bargain by selling inventory. Its automatic buyback uses its own committed proceeds to restore the sold quantity and repair any existing deficit for this asset. Net positive quote gain remains in Treasury cash; the configured share of eligible gain is credited to Protected Cash.

An otherwise unused BUY signal advances the campaign but does not open a BUY-origin Bargain.

### Accumulate Asset

A sale opens a Bargain. Its close reinvests proceeds into the asset. Net asset gains first repair inventory deficits. Only the surplus increases Target Holding.

An otherwise unused BUY signal may perform standalone accumulation using only Spendable Vault Reserve. Each confirmed fill repairs any deficit before raising Target.

Changing a policy objective updates every open Bargain for that asset. Closed Bargains retain their historical objective and economics.

## Bargain Economics

Every Bargain is valued from its own weighted opening execution price. The Bargain Goal is a gross favorable price-move threshold; fees are not added to that threshold. Internal fee estimation is used conservatively for sizing and round-trip validity checks, but is not an editable live strategy clause. Accounting uses only confirmed fills and preserves the actual fee amount and fee asset.

For `accumulate_cash`, ignoring fees, the favorable percentage move and quote PnL percentage are equivalent relative to opening notional. For `accumulate_asset`, dollar mark-to-market may be shown while open, but finalized economic gain is denominated in the asset and its percentage is relative to the Bargain's opening quantity/basis.

Buybacks run before new exposure. A terminal close finalizes restored inventory and any remaining deficit together.

## Adaptive Goal and peak buyback

At the SELL signal, use the asset's last 20 closed daily log returns (population standard deviation in percentage points, without annualization). If RV20 is unavailable, use `treasury.progression.close_profit_pct` (default 5%). A zero RV20 gives the 3% floor. Save the full-precision Goal with the Bargain and reuse it for retries. Each new level takes its own reading.

After fourteen full days, deduct one percentage point immediately and again every week. Increase the weekly deduction by one point after each eight deductions. Add the latest closed daily market adjustment once: each of BTC trend, asset efficiency and asset direction contributes −1 point for Up, 0 for Mixed or +1 for Down. Cap the result at the initial Goal. Missing direction data pauses adaptive evaluation.

`Goal = min(Initial Goal, Initial Goal − cumulative deductions + current adjustment)`.
There is no lower bound. The first eight deductions (days 14–63) are one
point each; days 70–119 deduct two points each week. The daily adjustment
replaces the previous one. New Bargains retain the Initial Goal captured at
opening. Legacy Bargains without a stored Goal or checkpoint use the fallback on first observation.

Reaching a nonnegative Goal allows a direct buyback. Reaching a negative Goal arms the Bargain unless the initial profitable price has already been reached. Once armed, both Goals cease to apply. Persist the highest observed minute close and buy at or below that peak times `(1 − RV20/100)`. Missing volatility pauses Armed execution. The peak has no expiry.

After an interruption, replay closed minutes from the saved observation, starting
no earlier than the first adaptive minute. Use the readings effective on each
UTC day. Process up to 1,000 minutes per asset per cycle and persist progress.
An incomplete page is retried. A recovering Bargain cannot buy back until its
observation reaches the latest closed minute and the current price also qualifies.
Legacy Bargains without an observation retain their actual age and start tracking
from the first available live close.

Automatic and manual buybacks use only the Bargain’s remaining net sale proceeds, including estimated fees. Both use fill-or-kill limit orders. A manual close overrides the timing of the buyback, including for older Bargains. It cannot draw on Spendable Cash, Protected Cash or another Bargain’s proceeds. The owner reviews the committed budget and projected inventory gap. If the reviewed quantity no longer fits the budget or inventory cap, a fresh preview is required. An unfilled order leaves the Bargain open.

Cash assets use surplus proceeds to repair their own missing coins before keeping cash. Asset accumulation uses the full available budget. In both cases, settlement records any missing units in Inventory Recovery and preserves Target. Actual fills, fees and quantity rounding determine the final gap.

The runtime refreshes balances, reserve, Swing state, and campaign state after every terminal fill. A retryable, non-terminal, or uncertain order stops the batch rather than risking duplicate spend.

## Policy And Target Holding

Minimum Holding protects a percentage of Target from automatic SELL campaigns. The inventory limits remain distinct:

- **Policy Sellable** is the economic surplus above the Protected Floor across all custody.
- **Custody Sellable** is the lesser of Policy Sellable and the quantity recorded in Binance custody; it initializes SELL campaign capacity.
- **Immediately Sellable** additionally applies the verified Binance free balance and is the execution-time order cap.

Target changes are intentional and durable:

- standalone accumulation and profitable asset Bargains increase Target only by net asset gains remaining after recovery;
- a manual Binance BUY increases Target by net received asset;
- a manual Binance SELL decreases Target by the total asset debit;
- deposits, withdrawals, and custody transfers do not rewrite Target;
- a Swing-linked close does not also apply the generic manual target ratchet.

Each automatic or manual ratchet has a durable identity, so retries and restarts cannot apply it twice.

## Cash And Capital

USDT has one shared accounting pool across all Spot assets:

- **Spendable** may fund automatic accumulation and explicitly requested manual actions.
- **Protected** is excluded from automatic strategy spending and loss coverage.
- **Committed** belongs to open Bargains and is not free reserve.

The Committed breakdown groups net reserved proceeds by asset. If those reservations exceed the vault balance, the aggregate shortfall is shown separately; it is not assigned to individual assets.

Protected Cash is owner-controlled. It can be moved between Protected and Spendable or explicitly authorized for a manual BUY or manual loss close. When Treasury/Futures Office transfers are enabled, the Free Cash control can transfer the full uncommitted reserve: Spendable Cash is consumed first and only the required remainder is taken from Protected Cash. Committed cash is never transferable. Every use or credit is persisted idempotently.

Confirmed Spot orders create both asset and quote accounting legs. A BUY debits USDT; a SELL credits USDT. Manual Binance trades change cash and Target but do not count as new external Invested Capital. Treasury deposits and withdrawals are external capital flows. This distinction keeps Total Gain from treating an internal exchange trade as a fresh contribution.

The overview keeps actual Treasury accounting separate from its benchmarks. Total Treasure is current asset value plus managed cash and unused Spot fee fuel at book cost. Total Gain remains Total Treasure less owner Invested Capital. In the overview and asset cards, Holdings shows the market gain on the manually funded part of Target at its manual cost basis, Manual shows realized standalone manual-sale PnL, and Bargains contains the strategy result. Its four parts are closed asset gains or shortfalls marked at the current price, net cash from closed Bargains, reserve accumulation PnL (current value less deployed cash), and open Bargain PnL.

### BNB Fee Fuel

The first live startup with Spot execution enabled sets a durable UTC tracking boundary. Existing BNB on Binance stays unmanaged; no historical fills or snapshots are rewritten. Before the first confirmed top-up, observed BNB fees are reported as untracked quantities, not as zero-cost fills.

A top-up is a separately confirmed BNB/USDT market buy with a USDT budget. The worker rechecks managed Spendable Cash and actual Binance funds. The cash debit and net BNB received are recorded together as a conversion, with no holding, target, or external capital movement. Unused fuel is valued at weighted-average acquisition cost, not market price.

Confirmed BNB fees on orders executed through Scrooge consume tracked fuel once per exchange trade ID. Gain Composition includes the book cost in Holdings+Fees, and the reserve's BNB Fee Fuel details list it separately as Fees. Bargain Cash PnL, Committed Cash, and order rules remain unchanged. Scrooge vs HODL excludes manual fee costs. Uncovered fees remain visible as untracked BNB and are not assigned a USDT cost.

An asset's Total Gain is the mark of its current Stack plus settled net sale proceeds, less the starting and subsequent acquisition costs. It counts each base trade once, including buys and sells belonging to open Bargains; quote ledger legs and the explanatory PnL components are not added again. Internal custody moves carry basis without generating a gain; withdrawals from Treasury remove the basis that leaves. Fees in the base or quote currency are reflected through net inventory or net cash respectively. Third-currency fees are not converted here.

Effective Cost measures recovery of the Target's basis per coin and is not a cost basis for the Gain Composition. It replays settled Bargains and Target changes in order. Closed cash gains reduce basis, asset gains can grow Target, and losses increase basis by the net cash spent or any inventory shortfall valued at settlement. A manual sell preserves the per-coin cost, while a manual buy averages against the previous Target. Open Bargain executions do not change Effective Cost.

**Gain Composition** shows Holdings+Fees, Manual and Bargains. Holdings+Fees
deducts tracked fuel cost from `holdings_pnl`. The four Bargain components
above are included in the Bargains total; adding them again would double-count
the result.

The independent HODL benchmark marks the owner-funded baseline at current
prices against its basis. Standalone owner trades redefine that benchmark.
`Scrooge vs HODL = Total Gain − HODL gain − realized manual gain + tracked manual fuel fees`.
The timeline uses daily snapshots and reconstructs older comparisons from the
ledger and saved market values where they reconcile. Missing comparisons leave
gaps. This calculation never changes accounting balances.

## Custody

- `deposit` brings an asset under Treasury management; a non-stable asset requires entry cost.
- `withdraw` releases managed quantity and its proportional cost basis.
- `custody_transfer` moves quantity between `unassigned`, `binance`, and `cold_storage` without changing total quantity, cost basis, or Target.
- Cold Storage contributes to Treasury value and policy floor economics but is never automatically sellable.
- `buy` and `sell` are economic executions, not aliases for custody intake or release.

## Execution Safety

**Close the Treasury** pauses new automatic Bargains and accumulation.
The bot keeps monitoring signals, managing existing buybacks and reconciling
submitted orders. Manual Spot actions retain their normal confirmations.
The pause survives restarts and is independent of Office. **Open the Treasury**
allows new decisions under the current rules; it does not replay missed orders.

The authenticated `POST /api/control/spot-entries` takes `paused`, the
`revision` from `GET /api/portfolio` → `spot_entries`, and `confirmation:
"CONFIRM_SPOT_ENTRIES"`. The bot rejects stale revisions, commands older
than 60 seconds and changes during an automatic entry. It commits the policy
and Treasury Ledger message together. The initial policy is unpaused at
revision zero. The owner cannot enable a disabled deployment with this control.

Set `SCROOGE_SPOT_EXECUTION_ENABLED=0` on the **bot** to disable automatic
Spot orders and on the API to disable manual execution requests. An Office
pause leaves Spot running. Manual execution requires both services enabled
and follows preview, explicit `CONFIRM_SPOT_ORDER`, runtime delivery, fresh-state
revalidation, Binance quantization, idempotent submission, confirmed fill
settlement, and Ledger recording.

The executor owns `stepSize`, `tickSize`, `minQty`, `maxQty`, and notional validation. It rounds quantities down immediately before submission and rechecks available balances and policy protection. Strategy openings also require the projected target close to remain exchange-valid.

An intent in `uncertain` or `accounting_error` state must be reconciled by Binance client order ID. Never issue a replacement merely because the API response was lost.

To keep an already registered duplicate BUY, cancel the corrective SELL on Binance first.
`docker compose run --rm ops-binance adopt-duplicate-buy --intent-id ID --sell-order-id SELL_ID`
uses bot credentials to verify the matching quantity and zero fills. If the operator
already confirmed cancellation with zero fills, use the offline command
`docker compose run --rm ops repair spot adopt-duplicate-buy --intent-id ID --confirm-sell-cancelled-unfilled`.
Follow the [maintenance procedure](../DEPLOY_DOCKER.md#one-shot-maintenance) and
insert `--apply PREVIEW_ID` before `adopt-duplicate-buy` only after review with the bot stopped.
Adoption adds the existing BUY to Target and its Effective Cost without replaying the
fill or changing Stack or cash. Never use this for a partially executed SELL.

### Historical Inventory Repairs

The one-off fee audit and inventory repair commands have been retired. Historical repair fills and reclassifications still replay in the Ledger: the managed Stack excludes the recorded unmanaged surplus, while the cash legs retain the full confirmed amounts. Policy displays verified repair surplus separately from any unexplained custody difference. An unfinished legacy repair must be reconciled separately and cannot be submitted or settled as an ordinary Spot order.

## Time And Presentation

Strategy timestamps, accounting boundaries, daily snapshots, and the overview's change-since-midnight values use UTC. `NEXT_PUBLIC_DISPLAY_TIMEZONE` changes only rendered timestamps. It does not change trading or accounting boundaries.

## Live And Replay

Live and backtest share the Spot domain rules, but not their adapters. Live uses rolling ticker observations, real balances, real order-book execution, and confirmed Binance fills. Replay uses historical one-minute Spot candles, next-candle-open fills, configured slippage/fees, and current cached exchange filters.

See [Spot Backtesting](spot-backtesting.md) before interpreting a sweep result as a live expectation.
