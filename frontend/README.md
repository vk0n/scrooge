# Scrooge Control Frontend

Next.js 14 operator interface for Scrooge's two live systems: Office / Futures and Treasury / Spot. Market Map and Ledger are shared supporting surfaces.

See [Scrooge's interface philosophy](../docs/interface-philosophy.md) for voice, ownership and visual hierarchy.

## Run

```bash
cd frontend
npm install
npm run dev
```

For split local development, set `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000`
before starting Next.js and open `http://127.0.0.1:3000`. Use the same hostname
for both services so the session cookie works. See [API setup](../api/README.md).
Compose uses `INTERNAL_API_BASE_URL=http://api:8000`.

## Pages

- **Office** (`/dashboard`) - Futures status, directional Market Intelligence, trade controls, performance, history, and My Contract. Review [pause and close behavior](../docs/futures-lifecycle.md#controls-and-upgrades) before issuing an instruction.
- **Treasury** (`/treasury`) - portfolio, Market Intelligence, Inventory Recovery, global and asset ledgers, holdings, custody, policies, manual Spot actions, and My Treasury Rules.
- **Market Map** (`/chart`) - Futures candles, engine-recorded indicators, trades and equity, or the selected Spot Bargain's price history and lifecycle.
- **Ledger** (`/logs`) - role-styled Office and Treasury events with filters and pagination.

## Treasury UX Contract

Both books use Parchment for scoped edits. Saving a revision and reloading
the bot are separate operations. Treasury exposes the Initial Goal. The
current Goal, Arm, Peak and RV20 trigger are calculated per Bargain.

The overview and per-asset screens are projections of the same API state. The global and per-asset Bargain lists render the same Bargain representation rather than maintaining duplicate frontend models.

The Vault Reserve card scrolls to and expands USDT. Holding rows expose custody, policy, and ledger sections. Open and closed Bargains show PnL in the objective's meaningful unit and percentage. Manual exchange actions always show preview/confirmation and wait for durable intent state.

Daily overview deltas use UTC midnight. `NEXT_PUBLIC_DISPLAY_TIMEZONE` changes only timestamp formatting.

## Auth And Updates

- `/login` exchanges credentials for a temporary server-side session in an `HttpOnly` cookie.
- `AuthGate` verifies the active server session before rendering operator pages.
- If a protected API request gets a `401`, or a live feed closes because the session expired, the operator view is hidden and replaced by `/login`.
- `Step Out` revokes the session; passwords are never stored in browser storage or WebSocket URLs.
- Office/Ledger prefer WebSocket updates and fall back to polling.
- Treasury refreshes its DB-backed projection periodically and after mutations.

## Notifications

The bell uses `frontend/public/sw.js` and the notifications API to subscribe, test, and unsubscribe Web Push. It requires browser service-worker support and server-side VAPID configuration.

## Build

```bash
npm run build
npm start
```

The interface supports desktop and compact mobile layouts with sticky desktop navigation and bottom mobile navigation.
