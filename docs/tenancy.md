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

Run the integration tests as an unprivileged OS user with the API dependencies
installed and PostgreSQL 17 binaries available:

```sh
SCROOGE_TEST_PG_BIN="$(pg_config --bindir)" python -m unittest discover -s tests -p test_tenancy.py -v
```

Tests start an ephemeral cluster on a private Unix socket and run queries as
separate restricted logins. Without `SCROOGE_TEST_PG_BIN` they are skipped.
Require a run with all directory tests enabled before accepting SaaS changes.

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
