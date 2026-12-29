# Office: live Futures reconciliation

Use **one** live bot writer per database and account, with a dedicated One-way
USD-M symbol. Do not share the symbol with another strategy. The SQLite intent
is not a distributed lock. Upgrade bot, API and frontend together, preferably
while flat with no pending commands or orders. Keep a database backup. An older
client cannot safely target a position without its position ID.

## Realtime BTCUSDT sizing

The live and simulated realtime BTCUSDT paths use the previous completed UTC
day of Binance **Spot** BTCUSDT. History starts on 2020-01-01. Each indicator
votes Up (+1), Mixed (0) or Down (−1):

- EMA50: the five-day slope must agree with the close relative to EMA50.
- ER20: follow the 20-day move when absolute efficiency is at least 0.30.
- Wilder ADX14: follow the DI direction when ADX is at least 25.

Sum the votes for a long and negate the sum for a short. RSI still affects
entry and exit signals. The selected side determines manual sizing.

| Directional score | Confidence | Allocation |
| --- | --- | ---: |
| −3 or −2 | Very Low | 50% |
| −1 | Low | 62.5% |
| 0 | Neutral | 75% |
| +1 | High | 87.5% |
| +2 or +3 | Very High | 100% |

Three Mixed votes give 75%. When opposing votes cancel, automatic entries
pause and manual entries use 75%. Missing or stale data pauses automatic
entries and gives manual entries 50%. All normal execution checks still apply.
Office estimates the 95% margin cap from a wallet snapshot. Live execution
checks available margin before applying the allocation and validates the
exchange lot size. The preview can differ from the submitted quantity.

## Controls and upgrades

`stop` blocks new Futures entries and clears a pending manual suggestion.
Management of the existing position and Spot execution continue. **Close the
Floor** with a position requests a close followed by a pause. An accepted
manual suggestion can resume a paused floor. `restart` reloads both contracts
while preserving the pause state.

Keep the configured symbol and leverage consistent with any open position.
Wait for settlement and resolve outstanding orders or reconciliation issues
before changing either. The checked-in 3× preset does not establish what
leverage is currently mounted or in use at Binance.

## What the operator sees

- Entry or exit pending: the bot persisted a unique client order ID before
  submission. It queries the same order after a timeout or restart. It does not
  submit another order to resolve uncertainty. There is no automatic expiry for
  unknown outcomes, including a crash between persistence and submission.
- Reconciliation warning: new Futures entries are blocked. Account events
  request a fresh REST check; a flat snapshot alone does not erase a trade.
  Confirmed exposure can still be managed if direction, entry and size match.
  Pending orders must be resolved before another order for that position.
- External exit (including liquidation) or unmanaged position: the floor is
  paused across restarts. Compare Binance positions, executions and open orders
  (including conditional orders) with Office. Once the discrepancy is resolved,
  explicitly resume the floor. Restarting the process is not acknowledgement.
  This pause does not disable Treasury Spot execution.
- A stale close or level edit cannot target a different position. Refresh Office
  before issuing a new instruction. Futures start, suggestion, close and level
  commands expire after 60 seconds; stop remains available.

Read the local snapshot, outstanding references and five recent exits without
Binance credentials:

```sh
docker compose run --rm --no-deps ops inspect futures
```

This is **not** a live exchange lookup. Check the observation timestamp.
If the result stays unknown, retain the snapshot and compare client/order IDs
and fills on Binance. Do not delete pending flags or blindly repeat the order.
Legacy positions without a verifiable entry order, unsupported commissions,
reversals, additions and truncated execution windows can require manual review.

## Accounting boundary

The opening order's last execution ID anchors the position. Partial reductions
update remaining size; a closed trade is recorded only when executions cover
the full original size. Later executions do not enter the same trade just
because they share a timestamp. History, state, event and Ledger entry commit
together. No historical trades are recreated on deployment.

Trade PnL is the sum of realized PnL from closing fills less opening and
closing USDT execution commissions, not the wallet delta. Separately posted
funding, insurance and liquidation charges are not reconciled by this calculation.
A nonzero commission in another currency blocks final settlement rather than
being counted as zero. ROI uses original entry notional divided by leverage.

## Optional fixed emergency stop

`SCROOGE_FUTURES_EMERGENCY_STOP=0` by default. Validate the exchange integration
in an isolated test environment before enabling it. With `1`, new positions
request a reduce-only mark-price stop after the entry is verified. This is
the original Safety Net rounded to tick size, **not** a trailing stop.
Changing the local Safety Net does not update the exchange trigger.

There is no confirmed protection while entry or stop confirmation is pending.
If size changes, check coverage on the exchange: the bot does not resize or
blindly replace a stop. Only the stop identified for that position may be
canceled during settlement. Turning the option off does not remove a stop
already tracked on an existing trade.
