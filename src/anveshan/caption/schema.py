"""Caption output schema (sent to both APIs as a JSON schema) and phase -> time conversion.

Times come from the window, not the model: asking for exact timestamps produced invented rows in
an earlier test, so each event only says which third of the clip it mainly happens in.
There is deliberately no `confidence` field: self-reported confidences are poorly calibrated,
and every extra field is one more thing a small model can get wrong.
"""

import copy
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1
Phase = Literal["early", "middle", "late"]
PHASES: tuple[str, ...] = ("early", "middle", "late")


class CaptionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    who: str = Field(description="visible description of the actor(s)")
    action: str = Field(description="what they do, concretely")
    objects: list[str] = Field(description="objects involved")
    where: str = Field(description="where in the scene")
    phase: Phase = Field(description="which third of the clip the action mainly happens in")
    anomaly: bool = Field(description="true only for theft, fighting, vandalism, accidents, fire, falls, weapons, arrests")


class CaptionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene: str = Field(description="short description of the setting")
    events: list[CaptionEvent]


def json_schema(max_events: int) -> dict:
    """JSON schema for the APIs, with the events cap. Pydantic validation applies the same cap.

    `$defs`/`$ref` are inlined and `title`s dropped: both APIs then see one plain, self-contained
    schema, and structured-output backends differ in how well they resolve references.
    """
    schema = copy.deepcopy(CaptionResult.model_json_schema())
    defs = schema.pop("$defs", {})

    def inline(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return inline(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            return {k: inline(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [inline(x) for x in node]
        return node

    schema = inline(schema)
    schema["properties"]["events"]["maxItems"] = max_events
    return schema


def parse_result(text: str, max_events: int) -> CaptionResult:
    """Validate raw model text. Raises pydantic.ValidationError (incl. bad JSON) or ValueError."""
    result = CaptionResult.model_validate_json(text)
    if len(result.events) > max_events:
        raise ValueError(f"{len(result.events)} events > max_events {max_events}")
    return result


def phase_interval(start: float, end: float, phase: str) -> tuple[float, float]:
    """The third of [start, end] named by phase. Uses the real window end, so a truncated last
    window is split into thirds of its own length."""
    i = PHASES.index(phase)
    third = (end - start) / 3
    return start + i * third, (end if i == 2 else start + (i + 1) * third)
