# Scrooge Design System

**Decision record · Phases I–III.** Start with [Scrooge's interface](interface-philosophy.md).
Phase I defines the target experience. Phase II supplies the shared CSS and
icon artwork. Phase III supplies composable React controls. Phase IV integrates them into existing screens. References to
navigation, copy and states below are acceptance criteria for that work.

## Phase I — Definition

### SDS-01 · Principles

1. **Scrooge handles the complexity.** Let the owner check the outcome without reconstructing a calculation.
2. **Quiet by default.** Healthy connections, retries and background refreshes stay out of sight.
3. **Speak when it matters.** Interrupt for a material change, uncertainty or decision.
4. **Show the outcome first.** Give the most important result the strongest type.
5. **Details on demand.** A short explanation expands in place. A task with its own history gets a view.
6. **Every action has a clear consequence.** Show the affected asset, scope and irreversible effect before consent.
7. **Preserve context.** Returning restores the place the owner left.
8. **Consistency builds trust.** Keep names, signs, precision and control behavior stable across devices.
9. **Motion has a purpose.** Use movement to explain a change of depth. Market ticks never move controls.
10. **Keep Scrooge unmistakably Scrooge.** Preserve the dark desk, monospace figures, personal voice and restrained gold.

Before adding a field, ask whether it changes understanding, a decision or
trust. Omit internal machinery with no owner-facing purpose. For example, a
strategy's next goal can matter; the intermediate volatility calculation can stay private.

### SDS-02 · Information architecture

| Destination | Daily view | Next section | Deeper views |
| --- | --- | --- | --- |
| Office | Scrooge's assessment and Current Trade | Scrooge introduces the results | Trade, exit on Market Map |
| Treasury | Overview with inline Bargains, Map and Timeline | Assets | Asset → Bargains, Vault Reserve |
| Market Map | Chart and selected subject | — | Trade time, asset or Bargain, indicator toggle |
| Ledger | Events, scope and search | — | Event on Market Map |

**My Contract** opens from a quill beside its Office or Treasury tab. On
single-panel screens the active view owns the tools in the top bar.
Use the same position in both. Give it a contextual accessible name such as
“Office: My Contract” and a visible label in the destination. Opening it
shows the current terms; editing and applying changes are deliberate steps.
Keep it out of daily scrolling. Keep Daily Report, the existing bell and
Step Out global. Keep the login greeting “Hello!” / “I am Scrooge...” and
124 / 148 px brand artwork at the existing breakpoints.

### SDS-03 · Navigation and return

* Keep four destinations. On wide screens the left pane owns Office / Treasury
  and the right owns Market Map / Ledger. A detail opens in its originating
  pane; a map link targets Analysis without replacing the trading context.
* Within Office and Treasury, use natural vertical scrolling with `y proximity`
  at the two section starts. Use plain headings without links between sections.
  Keep the scroll region keyboard accessible.
  Snap only where it helps: no mandatory paging, wheel interception, full-height
  blank fillers, nested snapping lists or snapping during editing. Preserve
  access to the end of a section taller than the viewport.
* Use a short lateral transition for depth (asset → that asset's Bargains).
  Overview Bargains expands in place, directly below the summary, so the
  owner can compare sorted results with Gain Composition.
  A visible Back action, browser Back and Android Back unwind one level.
  Support ordinary links, keyboard and taps. Keep horizontal gestures available
  for charts and the OS. A direct link without a parent returns to its logical list.
* Keep route and object identity in navigation history. Store list scope,
  search, sort, page/cursor, anchor row, offset and return focus per view in
  session memory. Preserve through rotation, resizing, pane expansion and
  changes of the opposite pane. Restore by stable ID after loading; if missing,
  show the closest surviving row and explain when necessary. Clear on logout.
  Never store balances, free-text searches or draft orders in persistent preferences.
* A jump to a filtered-out item must reveal it. Restore the earlier filter on
  return. A new Ledger entry must not displace a row being read.
* On entry focus the detail heading; on return focus the origin without
  scrolling twice. Fullscreen confines focus and Escape restores the trigger.
  Cancel unsubmitted consent when the subject or layout context is lost.
  Preserve the receipt of any already submitted instruction.

### SDS-04 · Financial hierarchy

| Situation | First glance | When requested |
| --- | --- | --- |
| Office, open Trade | Floating PnL, side, progress track, protection issues | Entry, sizing, margin, levels and management in one expansion |
| Office, waiting | Search or pause state, Vault, reason for a block | Market Intelligence, suggestions |
| History | Result and period, closed Trades | Fees, timestamps, reason and exit map |
| Treasury | Total Treasure, Total Gain, reserve issues, open Bargains, allocation, timeline | Gain Composition, sorted Bargains, reserve breakdown |
| Assets | Asset, allocation, 24h change, stack/target, cost, price, value, open Bargains, Total Gain | Gain Composition first, custody, recovery, activity and actions |
| Bargain | Asset, phase and distance to next action | Goal path, economics, executions |
| Map | Subject, price, timeframe, explicit historical context | Indicators, events, equity |
| Ledger | What happened, when, asset and outcome | Related map and context |

Exceptions affecting a decision take precedence over routine status. Keep
amounts and units together. Use signed, tabular figures and enough precision
to distinguish a small holding from zero. Missing → `—`; confirmed zero → `0`
at the relevant precision. Use a literal side label independently of PnL.
Holding tint follows Total Gain. **Close Trade** reflects floating PnL
(gain / loss / neutral for zero or unknown); the confirmation still explains
the market exit and whether new entries remain enabled.
**Close the Floor** is a door icon beside the Office quill. With a position it requests a close and
pauses new Trades; without one it pauses new Trades only.

### SDS-05 · Voice

Use first-person, plain English for Scrooge, verbs for the owner and literal
labels for figures. One idea per strip; use a second sentence for the owner's
next step only when needed. Preserve `Trade` / `Bargain` and `Office` /
`Treasury`. Keep technical names in code and use `spot_*` / `futures_*`
for market-specific files.

| Context | Example |
| --- | --- |
| Ledger | I record every important event here. |
| Latest Daily Report | Good day, Sir. |
| Stale quote | I haven't received a fresh price for BTC yet. |
| Unconfirmed execution | I'm checking whether Binance filled your order. |
| Market exit | I'll close your BTCUSDT position with a market order. |
| Estimate beside preview figures | The final price and PnL may vary. |
| Saved terms, activation unknown | I've saved your terms. I'm checking which version is in use. |

### SDS-06 · Feedback and exceptions

| Evidence | Owner experience |
| --- | --- |
| Initial read | Reserve the geometry; no invented zeros. |
| Healthy refresh or reconnect within tolerance | Keep values steady. Omit “Live”, “Now”, age counters and routine transport messages. |
| Missing or stale source | Identify the affected quote, balance or position beside the decision. Mark retained figures as last confirmed. Show the date/time if it resolves ambiguity. |
| Historical context | Show the selected period or event date and a return action. Distinguish any current quote from the historical reading. |
| Review required | Say what is blocked and what remains possible. Keep the explanation visible while the issue persists. |
| Submitted / partial / unknown | Show confirmed progress. Retain a durable receipt, reconcile before offering a retry. |
| Resolved | Clear the exception on fresh evidence. Keep meaningful events in Ledger. |

Evaluate source timestamps separately from transport and response times.
Use the existing trading safeguards and source-specific limits. An open socket
does not prove freshness. Technical visibility rules never change execution
eligibility. No optimistic fills, automatic resubmission or assumed activation
of a saved contract. Keep emergency exits reachable under existing guards.
Focus Cancel first for irreversible actions. Invalidate expired or changed
previews; label estimates even when the quote is fresh.

## Phase II — Foundations

[tokens.css](../frontend/styles/tokens.css) is the source of values.
[foundations.css](../frontend/styles/foundations.css) binds them to document
defaults, existing layout modes and accessibility preferences. Use semantic
roles in new CSS. Existing short names remain aliases during migration.

### SDS-07 · Color

| Role | Use |
| --- | --- |
| `--sds-speech-*` | Burgundy, Scrooge's voice only |
| `--sds-owner-*` | Blue, owner instructions |
| `--sds-selection`, `--sds-focus` | Gold, current destination and keyboard focus; underline/outline distinguishes them |
| `--sds-profit`, `--sds-loss`, `--sds-neutral` | Signed outcomes on dark paper; use the brighter `-on-tint` roles over colored surfaces |
| `--sds-warning`, `--sds-error` | Exceptions with text; use an explicit action label for danger |

Aim for WCAG 2.2 AA. Check normal text at 4.5:1, large text and essential
non-text cues at 3:1 against the actual background including composited tints.
Never rely on hue alone. Keep strategy and series colors independent of outcome.

### SDS-08 · Typography

Keep the existing typewriter and dialogue stacks, with system monospace
fallbacks. Use rem-based role sizes. At a 16 px root: 24 primary result,
18 prominent figure, 16 heading/input, 15 reading, 14 compact body, 13
supporting, 12 metadata. Reserve 11 for tight chart annotations. Keep signs,
units and fractional precision legible at 200% text zoom. Let labels wrap
before reducing numerical precision. Give each view a named heading and keep
the heading hierarchy independent of visual size.

### SDS-09 · Geometry

Use 4, 8, 12, 16, 24 and 32 px steps. Reserve 2 px for optical alignment.
Compact legacy insets are named exceptions. Prefer 44 px touch areas, 36 px
dense pointer controls and a minimum 24 px target or equivalent spacing.
Separate hit boxes from glyph size. Align values by baseline. Reserve space
for signs and changing magnitudes. Align paired speech strips to the taller
message without truncation.

### SDS-10 · Surfaces

Canvas → panel → paper or inset. Neutral analytical surfaces carry data.
Use a divider or space before adding a nested box. Keep shadows for a raised
layer or dialog. Concentric corners share a center: subtract the inset and
border from the outside radius. A focus ring stays visible in forced colors.

### SDS-11 · Iconography

Use a 24-unit SVG grid, round joins and caps, `currentColor`, outline by
default. Render at 16, 18 or 24 px; pair regular text with a 1.5 px stroke
and stronger text with 2 px. Align optical centers. See the
[contract quill](../frontend/public/icons/contract-quill.svg). Inline SVG
inherits text color; an external SVG needs a mask for tinting. Hide decorative
icons from assistive technology. Give icon-only actions an accessible name
and a discoverable label. Keep the existing notification bell.

### SDS-12 · Motion

Press 120 ms, feedback 140 ms, disclosure 180 ms, depth 240 ms. Favor
interruptible opacity and short transforms. No entry choreography on quote
updates. Use proximity scrolling only with normal motion. Reduced motion
removes discretionary travel, transitions and snapping. Completion must
never depend on an animation event. Keep timeouts independent of CSS.

### SDS-13 · Responsive layout

Use [workspace.ts](../frontend/lib/workspace.ts) for layout selection and
split bounds. Width and height are CSS pixels. At 960 × 540 or above in
landscape use the resizable workspace (50/50 default). Otherwise show one
view, with bottom navigation and a compact top bar at every single-panel width.
Use the actual pane width for internal adaptation (existing `view` container
queries at 600, 820 and 1080 px). Input capability is independent of layout.
Account for safe areas, the soft keyboard and zoom. Keep navigation and
acknowledgement controls reachable without horizontal page scrolling.

### Foundation review

Review examples on 320 × 640, 412 × 915, 915 × 412, 854 × 1366,
960 × 540, 1366 × 854 and 1920 × 1050, including extreme splits. Check
gain/loss/zero/missing, long warnings, keyboard return and reduced motion.
Test Back and rotation with an active filter. Verify focus containment and
actual touch gestures on hardware before release. Keep synthetic examples
local; never commit portfolio snapshots or credentials.

## Phase III — Components

Import from [components/ui](../frontend/components/ui/index.ts). The root
layout loads the scoped CSS once, after the legacy panel styles.
The page owns data, routing, filters, permissions and effects. A
component displays the supplied state and reports intent. It never contacts an
exchange or issues a financial command. Keep active views on their existing
paths until their Phase IV migration.

### SDS-14 · Actions

`Button` defaults to `type="button"`. Use `type="submit"` only inside the
intended form. `pending` disables activation and exposes `aria-busy`; keep a
pending receipt visible separately. `IconButton` requires a label.
`ContractAction` names the owning area. `CloseTradeAction` calls `onReview`
and reflects signed floating PnL independently of the confirmation's danger tone.

### SDS-15 · Fields

`Input`, `SearchField` and `Select` associate their visible label, hint and
validation error with the native control. Keep amount drafts as strings until
validated. `Switch` is a binary preference, never a shortcut to submit an order.

### SDS-16 · Surfaces

`Card` groups related content. Use `Disclosure` for short native details,
`Badge` for a literal state, `Skeleton` on initial load and `EmptyState` for a
confirmed empty result. Keep the previous reading during background refresh.

### SDS-17 · Figures

`Metric` labels one figure. `FinancialValue` takes a number or a missing
reading, a unit (`"USD"`, `"%"`, `"count"` or `{asset: "BTC"}`), optional
`decimals` and `outcome`. Percentages are already percentage points. `PriceValue`
and `PercentageValue` are unit shortcuts. A price or balance has no gain tint.
`outcome` adds signs and tone. Below display precision, `<$0.01` and `>−$0.01`
preserve direction. Pass the actual source precision when reviewing an order.
Never parse a display string back into an instruction.

### SDS-18 · Navigation

`SegmentedControl` is a labeled group of pressed buttons for filters.
`Pagination` takes a one-based page and optional `later` / `earlier` callbacks.
Omit a callback at the boundary. `DailySections` takes `first` and `second`
with headings and **no jump links**. Constrain its height only when it owns
the scroll area. `DetailHeader` focuses the new heading; the view restores
the originating control, scroll anchor and filter on Back.

### SDS-19 · Dialogs and consent

Mount `Dialog` while open. Supply a visible dismissal control and handle Escape
with `onDismiss`. For financial instructions use the existing `useConfirmation`
hook, render its `dialog`, and continue only on explicit acceptance. The scope
must identify the reviewed subject and material terms. Pass `expiresAt` in
epoch milliseconds for expiring previews and `estimateNote` for indicative
figures. Keep command-level guards and reconciliation in the owner.

### SDS-20 · Scrooge patterns

`ScroogeMessage` carries the voice. `RiskNotice` renders only an actual issue;
reserve `urgent` for time-sensitive risk. `TradeDirection` carries the literal
side. Use the existing `TradeProgress` with `computeTradeProgress` for either
direction and Tail Guard. `BargainProgress` takes the server's phase and
distance to the named next event; it never extrapolates a goal. `AssetRow`
uses Total Gain for its tint, `PerformanceSummary` accepts period results and
`LedgerEntry` separates the event's machine time, display time and map subject.

Run `node --test tests/*.test.cjs` from `frontend`. Also exercise native
dialogs, reduced motion, keyboard return, touch sizes and overflow in a browser.

## Phase IV — Integration

* Keep the existing scroll owner: the document in single-panel mode and the
  selected workspace view in split mode. Use section starts for proximity
  snapping. No secondary navigation between the two daily sections.
* The quill reads the saved configuration on demand. Closing the dialog
  preserves a draft while its panel remains mounted. Cancelling a revision
  reloads the saved copy. A configuration decision belongs to its open editor.
* On desktop both tabs expose their mode controls without switching views.
  Keep confirmation, current permissions and command feedback available
  even when the other trading panel is selected.
* Office groups Vault, Trade and Market on a transparent strip with fine dividers.
  Trade shows floating PnL while a position is open. Use a magnifier for
  Seeking Long or Seeking Short and a sleeping moon for Resting. Pending
  or blocked entries take priority over search and rest.
  Scrooge names Bitcoin and mentions leverage without quoting the multiplier.
  Keep the exact pair, side and leverage in the technical details.
  On narrow panels, Market spans a second row. Pair the mood with a trend icon.
  Omit commentary, indicator values and sizing calculations.
* **Close the Treasury** is the vault icon beside the Treasury quill.
  Confirm the pause of new Bargains and automatic accumulation. Existing
  buybacks and manual trades remain available. While paused, show the
  owner's instruction with **Open the Treasury**. Confirm reopening because
  it can lead to immediate orders. A queued command is not a confirmed pause.
* Current Trade starts collapsed. Its summary includes only the progress
  track alongside the Trade summary. Opening it reveals entry and sizing,
  the complete progress display and actions without another disclosure.
  Give Manage Trade and Close Trade equal dimensions. Keep the management
  command blue and tint the close command by floating PnL. Align Safety Net
  and Treasure Mark prices, inputs and PnL previews. Stack the editors when
  space is limited. Armed Tail Guard levels remain read-only.
  When flat, show search or pause status alongside Vault. Use Scrooge's
  burgundy narration to separate the results from the current assessment.
  Show the period result, closed Trades and success rate together. A high win
  rate alone must not read as a financial gain.
* Keep Market Intelligence exclusive to Office. Start Treasury's second
  scroll section with Scrooge's introduction to the holdings. Snap
  to the message, as in Office history. Show the sort control beside the
  24h movement summary. Give each holding its own card without a second
  frame around the list. Exclude cash, disclose missing readings and show the strongest
  rise and fall. Keep phase counts and committed amounts with the Bargain
  filters. Show the inventory recovery gap on the Treasury Map.
* Treasury Map and Timeline remain visible in Overview. Preserve the full
  holding summary while collapsed. Keep the order and expanded holdings in memory when
  visiting the map. Search belongs in Ledger. Keep the asset symbol and
  portfolio share together on a single line.
* Opening an asset's Bargains keeps its holding mounted. Back restores the
  originating control and position. Individual rows expand in place in both
  lists. Never substitute another holding if the requested asset is missing.
  Keep asset and Overview filters, sort order and pagination separate.
* Use compact, neutral pagination for Trades, Bargains and Ledger. Gold
  chevrons move between pages; a double chevron returns to the first page.
  Keep the visible range and total between the controls. On narrow panels
  retain accessible names and 44px touch targets when hiding button text.
  On return from Market Map, reopen and focus the originating timeline link
  only if the same Bargain is still present on that page.
* Keep the Ledger scope, search, tone, cursor history and visible entry in
  memory across layout changes. Reanchor by entry ID when text reflows.
  Highlight the final result without replacing or shortening the narration.
* Use the workspace tab to expand a map. Share one header between the quote,
  candle interval and chart controls. Place the indicator toggle beside
  the chart legend. Keep its pressed state accessible.
  Keep historical chart context, report dates and execution times visible.
  Always label the quote “Last known price”. Report failures separately.
  Quote age alone does not establish a lost connection. Flag stale estimates
  when the owner reviews a Trade instruction.

### Alignment and responsive review

* Size Treasury summaries, Bargains, asset details and Office performance
  controls by their available width. Check both halves of a split workspace
  after moving the divider. Hidden breakdowns must not set the height of the
  visible summary. Keep the two primary amounts on the same baseline.
* Center peer controls, phase counts and comparable metric groups. Keep
  narration left-aligned and financial values in label/value rows aligned
  to the right. Use tabular figures and two decimal places for USD totals.
  Preserve extra precision for prices, quantities and small recovery gaps.
* Use the same six-character Bargain reference in lists, maps and cash
  events. Navigation and commands continue to use the full identifier.
  Empty filtered results must describe the filter, not the entire portfolio.
* Align the first line of Scrooge's messages across both panes. Center the
  contract and mode controls as a pair in the phone header. Use the mode
  control to reopen Office without duplicating the command in its body.
* Verify focus after cancelling a financial decision, restoring split view,
  and returning from an asset or Bargain map. Verify that the disabled
  submission state survives a changed or expired preview. Test both contract
  editors without submitting changes and check the read-only Tail Guard.
