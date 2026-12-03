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
| Accumulation BUY ladder | L1-L4 at rolling drops of `4% / 6% / 8% / 12%` |
| Cash campaign stakes | `10% / 20% / 30% / 40%` of frozen campaign capacity |
| Asset campaign stakes | `1% / 3% / 5% / 10%` of Spendable Vault Reserve |
| Bargain Goal | close at a `5%` gross favorable move from the Bargain basis |
| Campaign capacity | freeze `50%` of current custody-sellable Binance inventory |
| Full deployment | freeze all remaining custody-sellable inventory when at most `25%` of policy allowance remains |
| Waiter limit | at most `10` open Bargains per asset |
| Deep-loss relief | age `15d`, unrealized PnL at or below `-25%`, L1 reverse signal |
| Aging relief | age `30d` needs L3, `60d` needs L2, `90d` needs L1 |
| Capacity relief | enabled for Bargains aged at least `30d` |

The baseline belongs in the required `treasury` YAML subtree. `GET/POST /api/config/treasury-rules` reads and replaces only that subtree after strict validation. A config write reports that restart is required; it does not silently hot-swap a running strategy.

## Signal, Bargain Campaigns, And Accumulation Rearm

The signal is the percentage move from an approximately 24-hour-old reference price to the current price. It is rolling and independent of UTC midnight. `levels_pct` controls Bargain signals, while optional `accumulation_levels_pct` controls standalone `accumulate_asset` BUY deployments. When omitted, accumulation inherits `levels_pct` for backward compatibility.

- A move smaller than the applicable L1 is `HOLD`.
- A positive qualifying move uses the Bargain ladder and is a `SELL` opportunity.
- A negative qualifying move uses the Bargain ladder and is a `BUY` campaign signal for every policy.
- Reserve accumulation independently uses `accumulation_levels_pct` on negative rolling moves and does not replace or consume Bargain campaign levels.
- Treasury does not use the Futures Bollinger Bands, RSI, EMA, or ATR indicators.

Each asset has a durable directional Bargain campaign. Repeated polls at an already-consumed Bargain level do not act again. Reaching a new level applies the cumulative allocation for every newly crossed level without creating synthetic intermediate actions. `HOLD` preserves campaign state, while an actionable opposite direction starts a new campaign.

Executed levels are price-progressive within their own mechanisms. After the first SELL opening, a higher Bargain SELL level may open only above the previous level's confirmed average fill price. Reserve accumulation uses an independent four-level ladder and requires each later fill to be at least the configured percentage cheaper than the previous confirmed fill. Deeper levels in the same decline are not cooldown-limited, so all four levels may execute within one day. Live execution uses a fill-or-kill limit at the first valid Binance tick on the improving side, so a rejected order leaves only its own mechanism's level unconsumed. A direct jump executes once with the cumulative missing-level allocation. Bargain BUY signals remain campaign-only and never place reserve-accumulation orders themselves.

The accumulation ladder rearms only after price has recovered by the configured percentage from the cycle's local low and the rolling 24-hour signal has remained above its recovery threshold for the full confirmation window. The intercycle cooldown applies only to the first fill after rearm; it never blocks a deeper level in the active ladder. The live baseline is a `10%` recovery, rolling change at or above `-5%` for `12h`, a `24h` intercycle cooldown, and a `3%` minimum improvement between fills.

A SELL campaign freezes its capacity from inventory that is both policy-sellable and recorded in Binance custody. Cold Storage contributes to total ownership and Protected Floor economics, but never enlarges automated campaign capacity. Later Target, Minimum Holding, or custody changes affect future campaigns, not the frozen budget of the active one. Actual execution remains capped by the current Protected Floor, verified Binance free balance, and venue filters.

## Objectives

Every non-USDT policy has one of two objectives:

### Accumulate Cash

A SELL opportunity opens a Bargain by selling inventory. Its close buys back as much exchange-valid inventory as the Bargain's committed proceeds and any explicitly permitted reserve can fund. Net positive quote gain remains in Treasury cash; the configured share of eligible gain is credited to Protected Cash.

An otherwise unused BUY signal advances the campaign but does not open a BUY-origin Bargain.

### Accumulate Asset

A SELL opportunity also opens a SELL-origin Bargain. Its close reinvests proceeds into the asset. Positive finalized asset gain is measured in asset units and increases Target Holding exactly once.

An otherwise unused BUY signal may perform standalone accumulation using only Spendable Vault Reserve. The confirmed net asset acquired increases Target Holding exactly once.

Changing a policy objective updates every open Bargain for that asset. Closed Bargains retain their historical objective and economics.

## Bargain Economics

Every Bargain is valued from its own weighted opening execution price. The Bargain Goal is a gross favorable price-move threshold; fees are not added to that threshold. Internal fee estimation is used conservatively for sizing and round-trip validity checks, but is not an editable live strategy clause. Accounting uses only confirmed fills and preserves the actual fee amount and fee asset.

For `accumulate_cash`, ignoring fees, the favorable percentage move and quote PnL percentage are equivalent relative to opening notional. For `accumulate_asset`, dollar mark-to-market may be shown while open, but finalized economic gain is denominated in the asset and its percentage is relative to the Bargain's opening quantity/basis.

Profitable closes run before cleanup and new exposure. A terminal close does not leave an untradeable dust tail: restored inventory and any remaining deficit are finalized in the same lifecycle.

## Waiter Cleanup

Cleanup gives old, deeply losing, or capacity-blocking Bargains a controlled reverse-signal exit. It does not bypass the normal executor or accounting path.

The action order for one asset is deterministic:

1. Close Bargains that reached Bargain Goal.
2. Close every eligible waiter or capacity-relief Bargain, oldest first.
3. Execute the current campaign level opening or standalone accumulation.

The runtime refreshes balances, reserve, Swing state, and campaign state after every terminal fill. A retryable, non-terminal, or uncertain order stops the batch rather than risking duplicate spend.

## Policy And Target Holding

Minimum Holding protects a percentage of Target from automatic SELL campaigns. The inventory limits remain distinct:

- **Policy Sellable** is the economic surplus above the Protected Floor across all custody.
- **Custody Sellable** is the lesser of Policy Sellable and the quantity recorded in Binance custody; it initializes SELL campaign capacity.
- **Immediately Sellable** additionally applies the verified Binance free balance and is the execution-time order cap.

Target changes are intentional and durable:

- a standalone strategy accumulation increases Target by net acquired asset;
- a profitable `accumulate_asset` Bargain increases Target by finalized net asset gain;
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

Protected Cash is owner-controlled. It can be moved between Protected and Spendable or explicitly authorized for a manual BUY or manual loss close. When Treasury/Futures Office transfers are enabled, the Free Cash control can transfer the full uncommitted reserve: Spendable Cash is consumed first and only the required remainder is taken from Protected Cash. Committed cash is never transferable. Every use or credit is persisted idempotently.

Confirmed Spot orders create both asset and quote accounting legs. A BUY debits USDT; a SELL credits USDT. Manual Binance trades change cash and Target but do not count as new external Invested Capital. Treasury deposits and withdrawals are external capital flows. This distinction keeps Total Gain from treating an internal exchange trade as a fresh contribution.

The overview keeps actual Treasury accounting separate from its explanatory benchmarks. Total Treasure is current asset value plus managed cash, while Total Gain remains Total Treasure less owner Invested Capital. Each asset card presents that gain as the sum of the current holdings result, realized closed-Bargain result, standalone manual-sale result, and open-Bargain PnL. Manual sales remain separate from automatic Bargain accumulation. Standalone reserve accumulation contributes only its marked asset value less deployed quote cost; converting USDT into an asset is not itself a gain. Within Unrealized Holdings, `Closed Bargains 🪙` marks the signed net asset change from all closed Bargains at the current market price. A positive value is accumulated inventory; a negative value is the current value of an inventory shortfall. It is an explanatory subset of Holdings and is never added to Total Gain again. Within Realized, `Closed Bargains 💵` shows the signed net quote-cash change from the same closed Bargains.

The overview defines `Bargains Total` strictly as Open PnL plus `Bargains 🪙`, `Bargains 💵`, and standalone reserve-accumulation PnL. Manual is realized standalone manual-sale PnL. The displayed HODL component is the remaining baseline result after subtracting Bargains Total and Manual from balance-based Total Gain. This guarantees `HODL + Bargains Total + Manual = Total Gain`; the displayed HODL value is an additive attribution component rather than the independent HODL benchmark. `Bargains 🪙` and `Bargains 💵` are indented details already included in Bargains Total and must not be added a second time. The independent HODL benchmark remains available in the API and marks the current owner-funded baseline quantity at current prices against its owner-funded basis. Standalone owner trades intentionally redefine that benchmark. `Scrooge vs HODL` subtracts both this independent HODL benchmark and realized standalone manual PnL from Total Gain. The timeline plots daily snapshots recorded with that definition. For older snapshots it reconstructs the comparison from the ledger as of each snapshot and its saved market values, leaving a gap when those records do not reconcile. This comparison never changes accounting balances.

## Custody

- `deposit` brings an asset under Treasury management; a non-stable asset requires entry cost.
- `withdraw` releases managed quantity and its proportional cost basis.
- `custody_transfer` moves quantity between `unassigned`, `binance`, and `cold_storage` without changing total quantity, cost basis, or Target.
- Cold Storage contributes to Treasury value and policy floor economics but is never automatically sellable.
- `buy` and `sell` are economic executions, not aliases for custody intake or release.

## Execution Safety

Real Spot execution is disabled unless `SCROOGE_SPOT_EXECUTION_ENABLED=1` is set for both API and bot. Manual execution follows preview, explicit `CONFIRM_SPOT_ORDER`, runtime delivery, fresh-state revalidation, Binance quantization, idempotent submission, confirmed fill settlement, and Ledger recording.

The executor owns `stepSize`, `tickSize`, `minQty`, `maxQty`, and notional validation. It rounds quantities down immediately before submission and rechecks available balances and policy protection. Strategy openings also require the projected target close to remain exchange-valid.

An intent in `uncertain` or `accounting_error` state must be reconciled by Binance client order ID. Never issue a replacement merely because the API response was lost.

### One-Off Inventory Repair

Use `bot.spot_inventory_repair` for an audited fee shortfall on one Accumulate Cash asset with no open Bargains. For example, first preview:

```bash
docker compose exec -T -w /app bot python -m bot.spot_inventory_repair \
  --asset GRAM --repair-id fee-20261203-gram --max-shortfall 0.25 --max-extra-usdt 1
```

If the preview is acceptable, stop the live bot and do not trade the asset or move cash separately during the repair. Run the same options in a one-shot container:

```bash
docker compose stop bot
docker compose run --rm --no-deps --workdir /app bot python -m bot.spot_inventory_repair \
  --asset GRAM --repair-id fee-20261203-gram --max-shortfall 0.25 --max-extra-usdt 1 --apply
```

The command prices both bounded fill-or-kill orders before selling. It then sizes the BUY from the confirmed SELL and rounds it **up** to a valid lot. Only the net quantity needed to reach the unchanged Target joins the managed Stack. The surplus stays unmanaged on Binance and is shown separately in Policy. The Ledger keeps the full fill and cash movement without changing the owner-funded benchmark or counting the repair as a manual or Bargain result. Already settled repairs are not reclassified. Do not round ledger quantities or create phantom trades to remove dust.

The two orders are not atomic. If interrupted, use the **same repair ID** to inspect or resume; it will not sell again. If a BUY is confirmed to have no fills, preview and then explicitly apply with `--retry-buy` to retry only that leg. Do not start another repair while the previous one is unresolved. Start the live bot again after confirming `restored` or `already_at_target`, or after explicitly reconciling the outstanding operation.

To reclassify surplus already included in the managed Stack, use the same module with `--reclassify-surplus` instead of the trading options. Example with the live bot stopped:

```bash
docker compose run --rm --no-deps --workdir /app bot python -m bot.spot_inventory_repair \
  --asset FIL --repair-id unmanaged-20261203-fil --reclassify-surplus 0.01
```

The supplied amount is a safety ceiling, not the amount to subtract. The preview computes the exact recorded `Stack - Target`. Add `--apply` only after checking the preview. This appends one idempotent Ledger entry, leaves the real Binance balance and USDT untouched, and never places orders. Use a separate repair ID for each asset.

## Time And Presentation

Strategy timestamps, accounting boundaries, daily snapshots, and the overview's change-since-midnight values use UTC. `NEXT_PUBLIC_DISPLAY_TIMEZONE` changes only rendered timestamps. It does not change trading or accounting boundaries.

## Live And Replay

Live and backtest share the Spot domain rules, but not their adapters. Live uses rolling ticker observations, real balances, real order-book execution, and confirmed Binance fills. Replay uses historical one-minute Spot candles, next-candle-open fills, configured slippage/fees, and current cached exchange filters.

See [Spot Backtesting](spot-backtesting.md) before interpreting a sweep result as a live expectation.
