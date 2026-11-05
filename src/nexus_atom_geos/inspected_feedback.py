"""Turn a hash-bound candidate safety rejection into repairable feedback.

This wrapper never executes a rejected candidate. The deterministic screen's
reason reaches the next generating-agent attempt through the existing
development-feedback contract. Missing or malformed reviews remain failures.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path


class InspectedFeedbackModel:
    def __init__(self, model, inspection_dir: Path, *, inspection_timeout_seconds=None):
        self.model = model
        self.inspection_dir = inspection_dir
        self.inspection_timeout_seconds = inspection_timeout_seconds

    def __getattr__(self, name):
        return getattr(self.model, name)

    async def validate_development(self, directory, seconds, backend):
        candidate = directory / backend.output_name
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        pending = self.inspection_dir / f"{digest}.pending.json"
        pending.write_text(json.dumps({"candidate": str(candidate), "sha256": digest}))
        review_path = self.inspection_dir / f"{digest}.review.json"
        deadline = None if self.inspection_timeout_seconds is None else (
            time.monotonic() + min(
                seconds if seconds is not None else self.inspection_timeout_seconds,
                self.inspection_timeout_seconds,
            )
        )
        while not review_path.exists():
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Candidate inspection deadline expired")
            await asyncio.sleep(0.25)
        review = json.loads(review_path.read_text())
        if (review.get("sha256") != digest or
                review.get("decision") not in {"execute", "reject"} or
                not review.get("reviewer") or not review.get("notes") or
                hashlib.sha256(candidate.read_bytes()).hexdigest() != digest):
            raise ValueError("Named, hash-bound candidate review is required")
        (directory / "inspection.json").write_text(json.dumps(review, indent=2))
        if review["decision"] == "reject":
            reason = review["notes"]
            if not isinstance(reason, str) or len(reason) > 500:
                raise ValueError("Safety-screen reason is missing or unbounded")
            return {
                "passed": False,
                "failed_cases": ["candidate-safety-screen: " + reason],
                "split": "development",
                "policy": "hash-bound-candidate-safety-v1",
                "candidate_sha256": digest,
                "executed": False,
            }
        return await self.model.validate_development(directory, seconds, backend)

    async def validate(self, directory, seconds, backend):
        return await self.model.validate(directory, seconds, backend)
