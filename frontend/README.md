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

## Mobile terminal

On phones, use the bottom tabs to switch books. Tap **Scrooge** or the logo in
the header to return to Office. The section bar stays visible while
scrolling through a book. **Bargains** also opens the list if it is collapsed.

Office shows the open position immediately. **Manage Trade** reveals editing
controls. On the Treasury page, search and sort Holdings or filter the Bargains
Ledger. A holding, Bargain or trade link opens its own Market Map page. The
Futures chart supports swipe and pinch; Spot charts have range buttons and
fullscreen. The timestamps on Spot maps use UTC.

## Desktop workspace

Landscape windows at least 1400 × 720 CSS pixels show Office or Treasury on
the left and Market Map or Ledger on the right. Each side scrolls independently.
Switching tabs preserves drafts, filters and scroll positions within the desktop
session. The browser remembers the last tab pair and divider position for the
next sign-in. Direct URLs select the requested view. Smaller windows retain the
single-page layout and mobile navigation.

Drag the divider or focus it and use the arrow keys. Double-click or press
Enter to restore the 45/55 split. Expand either side with its corner button;
Escape restores the split. Chart fullscreen has its own Escape action.

The header shows both systems and the age of the last received report. Open
**Review** for warnings and use the system names to return to the relevant book.
Reports older than two minutes and quotes older than three minutes are flagged.
These are display thresholds only. Office and Market Map share one status socket.
Hidden panel subscriptions pause. The header refreshes hidden reports once a
minute, and a visible holding chart continues to use the Treasury snapshot.

Office opens the active trade with editing under **Manage Trade**. Closing a
trade and closing the floor have different effects on future entries. Always
check the confirmation. A processed instruction does not establish a fill.

**Treasury Timeline** shows daily vault value or the difference from HODL
over 7 days, 30 days or the available history. Missing daily observations
break the line. **Bargain Flow** shows daily counts for the last week or
weekly counts for all available history. The gold line tracks active Bargains
at each period's end; the latest period may be incomplete. Tap or hover to
inspect a date, or focus a plot and use the arrow keys. End returns to the
latest reading. Dates use UTC.

From a holding, compare daily value, quantity and price. **Vault vs HODL** is
portfolio-wide. Older snapshots may lack quantity and price. Bargain links
show Spot closes or candles, recorded fills, phase boundaries, the current
trigger and observed Goal changes up to arming. Older checkpoints may have no
Goal series. Phase filters only apply under **Open** and reset on status changes.
**Futures Map** returns to the configured Futures symbol.

Ledger search and tone filters cover all pages. Filtered results refresh over
HTTP once a minute; the unfiltered first page uses the live feed. Trade links
open a historical window around the event time. **Return to live** restores
the live chart. A linked Bargain opens its timeline when a recorded ID is available.

## Treasury UX Contract

Both books use Parchment for scoped edits. Saving a revision and reloading
the bot are separate operations. Treasury exposes the fallback Goal used when RV20 is unavailable. The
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
