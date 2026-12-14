"""Drop and recreate all tables of the configured database.

DESTRUCTIVE: every row in ``videos``, ``tracks`` and ``crops`` is lost.
Requires the explicit ``--yes`` flag. Run from the repository root:

    python3 -m scripts.reset_db --yes
"""
from __future__ import annotations

import argparse
import sys

from sqlalchemy.engine import make_url

from src.utils.config import get_database_url


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Drop all tables and recreate the schema.")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm that you really want to destroy all data in the target database.",
    )
    args = parser.parse_args(argv)

    target = make_url(get_database_url()).render_as_string(hide_password=True)
    print(f"Target database: {target}")

    if not args.yes:
        print("Refusing to continue without --yes. Nothing was changed.", file=sys.stderr)
        return 1

    # Imported lazily so that importing this module never opens a connection.
    from src.db.database import Base, get_engine, init_db
    from src.db import models  # noqa: F401  (registers tables on Base.metadata)

    Base.metadata.drop_all(bind=get_engine())
    init_db()
    print("Database reset: all tables dropped and recreated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
