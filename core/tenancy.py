"""Workspace ownership, independent of trading storage and exchange credentials."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

if TYPE_CHECKING:
    from psycopg import Connection


@dataclass(frozen=True)
class WorkspaceScope:
    user_id: str
    workspace_id: str


# Reserved for the existing single-owner process. Never a registry fallback.
SINGLE_OWNER = WorkspaceScope("legacy-owner", "legacy-workspace")


@dataclass(frozen=True)
class AccountScope:
    owner: WorkspaceScope
    account_id: str


class AccessDenied(PermissionError):
    def __init__(self) -> None:
        super().__init__("Access denied")


def provision_workspace(db: Connection, user_id: str) -> WorkspaceScope:
    """Called by the separate provisioning role after identity verification."""
    if (not isinstance(user_id, str) or not user_id.strip()
            or user_id != user_id.strip() or user_id == SINGLE_OWNER.user_id):
        raise ValueError("Invalid user ID")
    scope = WorkspaceScope(user_id, str(uuid4()))
    db.execute(
        "INSERT INTO tenancy.workspaces(workspace_id, owner_id) VALUES (%s, %s)",
        (scope.workspace_id, scope.user_id),
    )
    return scope


def _identifier(value: str) -> UUID:
    try:
        return UUID(value)
    except (ValueError, TypeError, AttributeError):
        raise AccessDenied() from None


class WorkspaceDirectory:
    """Caller supplies an idle PostgreSQL connection exclusive to this request."""

    def __init__(self, db: Connection):
        self.db = db

    @contextmanager
    def _transaction(self, scope: WorkspaceScope, *, disabling: bool = False):
        from psycopg.pq import TransactionStatus

        if self.db.info.transaction_status != TransactionStatus.IDLE:
            raise RuntimeError("Tenant context requires a new transaction")
        workspace = _identifier(scope.workspace_id)
        with self.db.transaction():
            self.db.execute(
                "SELECT set_config('scrooge.owner', %s, true), "
                "set_config('scrooge.workspace', %s, true)",
                (scope.user_id, str(workspace)),
            )
            lock = " FOR UPDATE" if disabling else " FOR SHARE"
            row = self.db.execute(
                "SELECT 1 FROM tenancy.workspaces "
                "WHERE owner_id = %s AND workspace_id = %s AND active" + lock,
                (scope.user_id, workspace),
            ).fetchone()
            if row is None:
                raise AccessDenied()
            yield workspace

    def require_workspace(self, scope: WorkspaceScope) -> WorkspaceScope:
        with self._transaction(scope):
            return scope

    def create_account(self, scope: WorkspaceScope) -> AccountScope:
        """Allocate an empty account slot. This grants no trading permission."""
        account_id = uuid4()
        with self._transaction(scope) as workspace:
            self.db.execute(
                "INSERT INTO tenancy.exchange_accounts(account_id, workspace_id) VALUES (%s, %s)",
                (account_id, workspace),
            )
        return AccountScope(scope, str(account_id))

    def list_accounts(self, scope: WorkspaceScope) -> list[AccountScope]:
        with self._transaction(scope) as workspace:
            rows = self.db.execute(
                "SELECT account_id FROM tenancy.exchange_accounts "
                "WHERE workspace_id = %s AND active ORDER BY account_id", (workspace,),
            )
            return [AccountScope(scope, str(row[0])) for row in rows]

    def require_account(self, scope: WorkspaceScope, account_id: str) -> AccountScope:
        with self._transaction(scope) as workspace:
            row = self.db.execute(
                "SELECT account_id FROM tenancy.exchange_accounts "
                "WHERE workspace_id = %s AND account_id = %s AND active",
                (workspace, _identifier(account_id)),
            ).fetchone()
            if row is None:
                raise AccessDenied()
            return AccountScope(scope, str(row[0]))

    def revoke_account(self, scope: WorkspaceScope, account_id: str) -> None:
        with self._transaction(scope) as workspace:
            result = self.db.execute(
                "UPDATE tenancy.exchange_accounts SET active = false "
                "WHERE workspace_id = %s AND account_id = %s AND active",
                (workspace, _identifier(account_id)),
            )
            if result.rowcount != 1:
                raise AccessDenied()

    def disable_workspace(self, scope: WorkspaceScope) -> None:
        with self._transaction(scope, disabling=True) as workspace:
            result = self.db.execute(
                "UPDATE tenancy.workspaces SET active = false "
                "WHERE owner_id = %s AND workspace_id = %s AND active",
                (scope.user_id, workspace),
            )
            if result.rowcount != 1:
                raise AccessDenied()
