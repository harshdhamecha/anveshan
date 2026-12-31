"""The answer format shared by the RAG baseline and the agent (Stage 7a, decision 0017).

`reason` and `evidence` come first, so the model says what it relies on before it commits to an answer.
"""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class InvalidAnswer(ValueError):
    """The message is written for the model: it gets one chance to fix the answer."""


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(description="One or two short sentences: which captions decide the answer, and why.")
    evidence: list[str] = Field(description="Handles of the captions the answer relies on, e.g. E2. Empty if none.")
    kind: Literal["time", "yes_no", "not_found"]
    start_s: float | None = Field(None, description="Only for kind time: start, in seconds from the start of the video.")
    end_s: float | None = Field(None, description="Only for kind time: end, in seconds from the start of the video.")
    value: Literal["yes", "no"] | None = Field(None, description="Only for kind yes_no.")

    @model_validator(mode="after")
    def _fields_fit_the_kind(self) -> Answer:
        times = (self.start_s, self.end_s)
        if self.kind == "time" and None in times:
            raise ValueError("kind time needs both start_s and end_s")
        if self.kind != "time" and times != (None, None):
            raise ValueError(f"kind {self.kind} must not have start_s or end_s")
        if self.kind == "yes_no" and self.value is None:
            raise ValueError("kind yes_no needs value: yes or no")
        if self.kind != "yes_no" and self.value is not None:
            raise ValueError(f"kind {self.kind} must not have value")
        return self


def parse_answer(raw: dict | None, *, duration_s: float, handles: set[str]) -> Answer:
    """Check a model's JSON against the format, the video's length and the captions it was shown."""
    if not isinstance(raw, dict):
        raise InvalidAnswer("the reply was not a JSON object in the required format")
    try:
        a = Answer.model_validate(raw)
    except ValidationError as e:
        raise InvalidAnswer("; ".join(
            f"{'.'.join(map(str, x['loc'])) or 'answer'}: {x['msg'].removeprefix('Value error, ')}" for x in e.errors())
        ) from None
    if a.kind == "time":
        end = round(duration_s, 1)  # the length the model was told
        if not 0 <= a.start_s < a.end_s:
            raise InvalidAnswer(f"start_s ({a.start_s:g}) must be 0 or more and before end_s ({a.end_s:g})")
        if a.end_s > max(end, duration_s):
            raise InvalidAnswer(f"end_s ({a.end_s:g}) is after the end of the video ({end:.1f} s)")
    if unknown := [h for h in a.evidence if h not in handles]:
        raise InvalidAnswer(f"unknown captions in evidence: {', '.join(unknown)}; use only {', '.join(sorted(handles)) or 'none'}")
    return a


def answer_schema() -> dict:
    """The JSON schema sent to the model, without Pydantic's titles and defaults."""
    s = Answer.model_json_schema()
    return {"title": "Answer", "type": "object", "additionalProperties": False, "required": list(s["properties"]),
            "properties": {k: {x: y for x, y in v.items() if x not in ("title", "default")}
                           for k, v in s["properties"].items()}}


YES_NO = re.compile(r"\W*(did|do|does|was|were|is|are|has|have|had|can|could|any\w*)\b", re.IGNORECASE)


def asks_yes_no(question: str) -> bool:
    """From the first word only: "did", "was there", "anything bad happen". A misspelled first word counts as no, so the
    question keeps every kind of answer."""
    return YES_NO.match(question) is not None


def held_to(field: str, schema: dict) -> dict:
    """The part of a request that makes the server write this JSON: each server has its own name for it."""
    return {field: {"json": schema} if field == "structured_outputs" else schema}


def described_format(yes_no_only: bool = False) -> str:
    """The strict format as text, with what each field means, laid out as gpt-oss was trained to read it (its "harmony"
    prompt format). A server that is made to write a format doesn't tell the model about it."""
    says = {k: v["description"] for k, v in Answer.model_json_schema()["properties"].items() if "description" in v}
    schema = strict_answer_schema(yes_no_only=yes_no_only)
    for v in schema.get("anyOf", [schema]):
        for name, field in v["properties"].items():
            if name in says:
                field["description"] = says[name]
    return f"# Response Formats\n\n## final_answer\n\n{json.dumps(schema, ensure_ascii=False)}"


def strict_answer_schema(max_evidence: int = 10, yes_no_only: bool = False) -> dict:
    """The same format with one variant per kind, each with only its own fields, and evidence held to handles.

    For models that break the format rules when left to follow them (Qwen3-VL-8B: 83% of tuning answers).
    It limits the form only: every valid Answer still fits. `yes_no_only` does more: "yes" or "no" is all it can say.
    """
    def variant(kind: str, extra: dict) -> dict:
        props = {"reason": {"type": "string"},
                 "evidence": {"type": "array", "items": {"type": "string", "pattern": "^E[0-9]{1,2}$"},
                              "maxItems": max_evidence},
                 "kind": {"const": kind}, **extra}
        return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}

    yes_no = variant("yes_no", {"value": {"enum": ["yes", "no"]}})
    if yes_no_only:
        return yes_no
    return {"anyOf": [variant("time", {"start_s": {"type": "number"}, "end_s": {"type": "number"}}),
                      yes_no,
                      variant("not_found", {})]}
