"""Opt-in daily compression totals, without request content or identifiers."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any


def default_database() -> Path:
    return (
        Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
        / "legroom"
        / "savings.db"
    )


class SavingsLedger:
    def __init__(self, path: Path) -> None:
        self.path = path.expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS legroom_daily (
                day TEXT PRIMARY KEY, requests INTEGER NOT NULL,
                before_tokens INTEGER NOT NULL, after_tokens INTEGER NOT NULL,
                priced_requests INTEGER NOT NULL, estimated_usd REAL NOT NULL)""")

    def record(self, before: int, after: int, price: float) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                """INSERT INTO legroom_daily VALUES (date('now'), 1, ?, ?, ?, ?)
                ON CONFLICT(day) DO UPDATE SET
                    requests=requests+1,
                    before_tokens=before_tokens+excluded.before_tokens,
                    after_tokens=after_tokens+excluded.after_tokens,
                    priced_requests=priced_requests+excluded.priced_requests,
                    estimated_usd=estimated_usd+excluded.estimated_usd""",
                (before, after, int(price > 0), (before - after) * price / 1_000_000),
            )

    def report(self) -> dict[str, Any]:
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            rows = [dict(row) for row in db.execute("SELECT * FROM legroom_daily ORDER BY day")]
        totals = {
            key: sum(row[key] for row in rows)
            for key in (
                "requests",
                "before_tokens",
                "after_tokens",
                "priced_requests",
                "estimated_usd",
            )
        }
        for item in [*rows, totals]:
            item["tokens_saved"] = item["before_tokens"] - item["after_tokens"]
            if not item["priced_requests"]:
                item["estimated_usd"] = None
        return {"totals": totals, "daily_utc": rows}
