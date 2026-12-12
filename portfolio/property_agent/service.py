"""Stateless orchestration. The caller owns the state between turns."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    city: Literal["Calama", "Santiago"] | None = None
    max_uf: int | None = Field(None, gt=0)
    min_beds: int | None = Field(None, ge=0, le=20)


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    state: Filters = Field(default_factory=Filters)
    patch: Filters


CATALOG = [
    {"id": "C1", "city": "Calama", "uf": 2400, "beds": 2},
    {"id": "C2", "city": "Calama", "uf": 3200, "beds": 3},
    {"id": "S1", "city": "Santiago", "uf": 3100, "beds": 2},
    {"id": "S2", "city": "Santiago", "uf": 4300, "beds": 3},
]


def search(filters: Filters) -> list[dict]:
    return sorted(
        (row for row in CATALOG if row["city"] == filters.city
         and row["uf"] <= filters.max_uf and row["beds"] >= (filters.min_beds or 0)),
        key=lambda row: (row["uf"], row["id"]),
    )


def step(turn: Turn) -> dict:
    # An omitted field preserves context. An explicit null clears it.
    state = Filters(**(turn.state.model_dump() | turn.patch.model_dump(exclude_unset=True)))
    missing = [key for key in ("city", "max_uf") if getattr(state, key) is None]
    result = {"state": state.model_dump(), "missing": missing, "matches": []}
    if missing:
        return dict(result, action="clarify", tools=[])
    matches = search(state)
    return dict(result, matches=matches, action="show" if matches else "no_match",
                tools=["search"])
