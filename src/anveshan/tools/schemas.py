"""Tool argument models and the schemas the planners see (Stage 5a, Part A).

The Pydantic models below are the one source of truth. Every description comes from the versioned prompt
file (docs/prompts/tools_v<N>.md), never from this code, because it is part of the prompt.

Rules that help a small planner (Qwen3-VL-8B through vLLM's hermes parser) and Gemini function calling
alike: flat arguments, basic types (string, number, integer, a small string enum), no nested objects, no
`anyOf`/`$ref`. Optional arguments are simply not `required`; a JSON `null` is accepted and means "not
given". With a fixed video (the eval's single-video questions) the `video` argument is removed from the
schema altogether.
"""

from __future__ import annotations

import copy
import math
import types
import typing
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from anveshan.tools.prompts import ToolPrompts

REGION_THIRDS = ("left", "centre", "right", "top", "bottom")


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator("*", mode="after")
    @classmethod
    def _finite(cls, v):
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("must be a finite number")
        return v


def _clean_text(v: str | None) -> str | None:
    if v is None:
        return None
    v = " ".join(v.split())
    return v or None


class SearchArgs(_Args):
    query: str = Field(min_length=1)
    after: float | None = None
    before: float | None = None
    k: int | None = None
    video: str | None = None

    @field_validator("query")
    @classmethod
    def _q(cls, v: str) -> str:
        return _required_text(v, "query")


class TimelineArgs(_Args):
    from_s: float
    to_s: float
    video: str | None = None


class ZoomArgs(_Args):
    from_s: float
    to_s: float
    question: str = Field(min_length=1)
    region: str | None = None
    video: str | None = None

    @field_validator("question")
    @classmethod
    def _q(cls, v: str) -> str:
        return _required_text(v, "question")

    @field_validator("region")
    @classmethod
    def _r(cls, v: str | None) -> str | None:
        return _clean_text(v)


class BoundariesArgs(_Args):
    from_s: float
    to_s: float
    action: str = Field(min_length=1)
    video: str | None = None

    @field_validator("action")
    @classmethod
    def _a(cls, v: str) -> str:
        return _required_text(v, "action")


class TracksArgs(_Args):
    from_s: float
    to_s: float
    kind: Literal["person", "vehicle", "all"] | None = None
    video: str | None = None


class ClipArgs(_Args):
    from_s: float
    to_s: float
    video: str | None = None


def _required_text(v: str, name: str) -> str:
    v = _clean_text(v)
    if not v:
        raise ValueError(f"{name} must not be empty")
    return v


# ---------------------------------------------------------------- JSON schema for the planners


def _base(annotation) -> tuple[object, bool]:
    """(the non-None type, whether None is allowed)."""
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) != 1:
            raise TypeError(f"only Optional[X] unions are allowed in tool arguments, got {annotation}")
        return args[0], True
    return annotation, False


def _json_type(tp) -> dict:
    if typing.get_origin(tp) is Literal:
        vals = list(typing.get_args(tp))
        if not all(isinstance(v, str) for v in vals):
            raise TypeError("only string enums are allowed")
        return {"type": "string", "enum": vals}
    m = {str: "string", float: "number", int: "integer", bool: "boolean"}
    if tp not in m:
        raise TypeError(f"tool arguments must be basic types, got {tp}")
    return {"type": m[tp]}


def parameters_schema(tool: str, args: type[BaseModel], prompts: ToolPrompts, scoped: bool) -> dict:
    props, required = {}, []
    for name, f in args.model_fields.items():
        if scoped and name == "video":
            continue
        tp, _ = _base(f.annotation)
        props[name] = {**_json_type(tp), "description": prompts.arg(tool, name)}
        if f.is_required():
            required.append(name)
    out = {"type": "object", "properties": props}
    if required:
        out["required"] = required
    return out


def openai_tool(name: str, description: str, params: dict) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": params}}


def gemini_declaration(name: str, description: str, params: dict) -> dict:
    """kwargs for google.genai.types.FunctionDeclaration (parameters_json_schema takes plain JSON schema)."""
    return {"name": name, "description": description, "parameters_json_schema": copy.deepcopy(params)}


# ---------------------------------------------------------------- response schemas (structured output)


def inline_schema(model: type[BaseModel]) -> dict:
    """A model's JSON schema with $defs/$ref inlined and titles dropped (as caption/schema.json_schema),
    so both structured-output backends see one plain, self-contained schema."""
    schema = copy.deepcopy(model.model_json_schema())
    defs = schema.pop("$defs", {})

    def inline(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return inline(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            return {k: inline(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [inline(x) for x in node]
        return node

    return inline(schema)
