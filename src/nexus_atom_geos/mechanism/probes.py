"""Bounded data-only counterexamples: agents cannot change the test oracle."""

import hashlib
import json
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class TransportProbe(BaseModel):
    """Data-only transport probe. Require abs(cx) + abs(cy) < 0.9.

    Both coefficients individually lie in [-0.45, 0.45], but choosing both at
    either signed endpoint is invalid. The combined constraint is strict.
    """

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    precision: Literal["float32", "float64"]
    pattern: Literal["constant", "smooth", "discontinuous", "random"]
    order: Literal[1, 5, 8, 10]
    cx: float = Field(ge=-0.45, le=0.45)
    cy: float = Field(ge=-0.45, le=0.45)
    mass_mode: bool
    mass_scale: float = Field(gt=0, le=2)
    background: float = Field(ge=-2, le=2)
    amplitude: float = Field(ge=0, le=3)
    seed: int = Field(ge=0, le=1_000_000)

    @model_validator(mode="after")
    def domain(self):
        if abs(self.cx) + abs(self.cy) >= 0.9:
            raise ValueError("Total Courant magnitude must be less than 0.9")
        return self

    def case(self):
        # All agent-proposed cases use 6x8 physical cells. The final test uses
        # 9x7, so agents cannot reproduce a final input by selecting a seed.
        n, m = 6, 8
        x = np.arange(n)[:, None] / n
        y = np.arange(m)[None, :] / m
        if self.pattern == "constant":
            q = np.full((n, m), self.background)
        elif self.pattern == "smooth":
            q = self.background + self.amplitude * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y)
        elif self.pattern == "discontinuous":
            q = np.where((x < 0.5) & (y < 0.5), self.background + self.amplitude, self.background)
        else:
            q = self.background + self.amplitude * np.random.default_rng(self.seed).uniform(
                -1, 1, (n, m)
            )
        identity = hashlib.sha256(
            json.dumps(self.model_dump(), sort_keys=True).encode()
        ).hexdigest()
        return dict(
            id="probe-" + identity,
            task="fv_tp_2d",
            precision=self.precision,
            field=self.pattern,
            q=np.pad(q.astype(self.precision), 3, mode="wrap").tolist(),
            order=self.order,
            cx=self.cx,
            cy=self.cy,
            mass_mode=self.mass_mode,
            mass_scale=self.mass_scale,
        )


class TransportAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rationale: str = Field(max_length=12000)
    constraints: list[str] = Field(max_length=12)
    probes: list[TransportProbe] = Field(max_length=4)
    source: str | None = Field(
        max_length=262144,
        description="Complete replacement source, or null to explicitly retain the supplied candidate in any workflow.",
    )
