"""Content-free, hash-chained records of GEOS translation role calls.

These are native role execution events. They complement APL's coordinator events;
they do not claim that two agents communicated directly or that a test passed.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path


def canonical(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: dict) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class HandoffLog:
    """Append one checked event per role outcome; only hashes, never source text."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def append(self, event: dict) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        previous = None
        if self.path.exists():
            records = self.verify()
            if not records:
                raise ValueError("Existing GEOS handoff log is empty")
            previous = records[-1]["event_sha256"]
        record = {
            "schema": "atom-geos-handoff-v1",
            **event,
            "previous_event_sha256": previous,
        }
        record["event_sha256"] = digest(record)
        with self.path.open("ab") as stream:
            stream.write(canonical(record) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        return record

    def verify(self) -> list[dict]:
        if not self.path.exists():
            return []
        records = []
        previous = None
        for raw in self.path.read_bytes().splitlines():
            record = json.loads(raw)
            given = record.pop("event_sha256")
            if (
                record.get("schema") != "atom-geos-handoff-v1"
                or record.get("previous_event_sha256") != previous
                or digest(record) != given
            ):
                raise ValueError("GEOS handoff log hash chain is invalid")
            record["event_sha256"] = given
            records.append(record)
            previous = given
        return records
