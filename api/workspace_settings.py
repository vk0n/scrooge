"""Account strategy snapshots for the isolated preview. No file or exchange I/O."""

from datetime import timezone

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from api.services.futures_contract import validate_contract
from core.spot_strategy_config import treasury_strategy_config_from_mapping


class RevisionConflict(ValueError):
    pass


class InvalidSettings(ValueError):
    pass


def _normalize(office, treasury):
    # These are complete Office clauses, never a patch against the owner's YAML.
    contract = validate_contract(office, {})
    if set(contract["params"]) != set(office["params"]):
        raise ValueError("Unexpected quantity thresholds for daily sizing")
    if not isinstance(treasury, dict) or "waiter_cleanup" in treasury:
        raise ValueError("Expected current Treasury rules")
    rules = treasury_strategy_config_from_mapping(treasury).as_mapping()
    return contract, rules


def read_settings(db, account_id, revision=None):
    with db.cursor(row_factory=dict_row) as cur:
        row = cur.execute("""
            SELECT revision,saved_at,office,treasury FROM books.strategy_settings
            WHERE account_id=%s AND (%s::bigint IS NULL OR revision=%s)
            ORDER BY revision DESC LIMIT 1
        """, (account_id, revision, revision)).fetchone()
    if not row:
        return None
    # Validate on read as well: never expose raw imported JSON or unknown keys.
    try:
        office, treasury = _normalize(row["office"], row["treasury"])
        if office != row["office"] or treasury != row["treasury"]:
            raise InvalidSettings("Noncanonical strategy revision")
    except (ValueError, TypeError, OverflowError) as exc:
        raise InvalidSettings("Invalid stored strategy revision") from exc
    return dict(revision=row["revision"], saved_at=row["saved_at"].astimezone(timezone.utc).isoformat(),
                office=office, treasury=treasury)


def save_settings(db, account_id, *, expected_revision, office, treasury):
    """Offline fixture writer only. Zero is the expected version for a new account."""
    if type(expected_revision) is not int or expected_revision < 0:
        raise ValueError("Expected a nonnegative revision")
    contract, rules = _normalize(office, treasury)
    with db.transaction():
        if not db.execute("""
            SELECT 1 FROM tenancy.exchange_accounts a JOIN tenancy.workspaces w USING(workspace_id)
            WHERE a.account_id=%s AND a.active AND w.active FOR NO KEY UPDATE OF a FOR SHARE OF w
        """, (account_id,)).fetchone():
            raise InvalidSettings("Account unavailable")
        current = read_settings(db, account_id)
        if (current["revision"] if current else 0) != expected_revision:
            raise RevisionConflict("Reload account settings before saving")
        if current and current["office"] == contract and current["treasury"] == rules:
            return expected_revision
        db.execute("""
            INSERT INTO books.strategy_settings(account_id,revision,office,treasury)
            VALUES (%s,%s,%s,%s)
        """, (account_id, expected_revision + 1, Jsonb(contract), Jsonb(rules)))
        return expected_revision + 1
