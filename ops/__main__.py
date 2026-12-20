"""Inspect and maintain the Scrooge runtime database."""

import argparse
import json
import sqlite3
from pathlib import Path

from ops import diagnostics, spot_reconciliation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ops", description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    check = commands.add_parser("check", help="Check local storage and summarize sync issues.")
    check.add_argument("--db-path", type=Path)
    inspect = commands.add_parser("inspect", help="Inspect local records without contacting Binance.")
    sections = inspect.add_subparsers(dest="section", required=True)
    sections.add_parser("futures").add_argument("--db-path", type=Path)
    treasury = sections.add_parser("treasury")
    treasury.add_argument("asset", type=str.upper)
    treasury.add_argument("--db-path", type=Path)
    repair = commands.add_parser("repair", help="Preview a reconciliation; use --apply to persist it.")
    spot = repair.add_subparsers(required=True).add_parser("spot", allow_abbrev=False)
    spot_reconciliation.configure_parser(spot)
    args = parser.parse_args(argv)
    try:
        if args.operation == "check":
            report = diagnostics.check(args.db_path)
        elif args.operation == "inspect":
            if args.section == "futures":
                report = diagnostics.inspect_futures(args.db_path)
            else:
                report = diagnostics.inspect_treasury(args.db_path, args.asset)
        else:
            report = spot_reconciliation.run(args)
    except (sqlite3.Error, OSError, ValueError, LookupError, RuntimeError) as exc:
        parser.exit(2, f"ops: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if report.get("issues") else 0


if __name__ == "__main__":
    raise SystemExit(main())
