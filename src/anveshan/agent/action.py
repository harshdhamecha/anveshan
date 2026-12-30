"""Question + first answer -> one visible action for find_boundaries (Stage 7b, Part C2).

RAG's answer doesn't say in words what to look for, and for "what happens after X" it must be the event after X. The
fixed script needs this step; the agent doesn't, because its planner writes the action itself. The times of the captions
are left out, and an action that names a time is refused: the vision model must not learn the first guess.
Cached under paths.zoom_cache/actions/.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from anveshan.ingest.runlog import write_json_atomic
from anveshan.tools.prompts import load_system_user
from anveshan.tools.schemas import inline_schema
from anveshan.tools.zoom import ask_checked, gemini_cost

A_TIME = re.compile(r"\d\s*(s|sec|secs|seconds?|min|minutes?)\b|\b\d+:\d\d\b", re.IGNORECASE)


class ActionReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str = Field(min_length=3)


@dataclass
class Action:
    text: str | None  # None: no valid reply
    cost_usd: float
    tokens_in: int
    tokens_out: int
    cached: bool


def parse_action(text: str) -> str:
    action = " ".join(ActionReply.model_validate_json(text).action.split())
    if A_TIME.search(action):
        raise ValueError("the action names a time")
    return action


async def action_text(s, client, vision: str, question: str, reason: str = "", captions: list[str] | None = None) -> Action:
    """captions: the text of the captions the answer cites, without their times."""
    prompt = load_system_user("action", s.action.prompt_version)
    user = prompt.user.format(question=question, reason=reason or "(there is no first answer)",
                              captions="\n".join(f"- {c}" for c in captions or []) or "(none)")
    inputs = {"user": user, "prompt_sha256": prompt.sha256, "model_id": client.model_id,
              "request": dict(client.request_settings(), max_tokens=s.action.max_tokens)}
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()
    path = s.paths.zoom_cache / "actions" / f"{key}.json"
    if path.exists():
        rec = json.loads(path.read_text())
        return Action(rec["action"], 0.0, rec["tokens_in"], rec["tokens_out"], True)

    async def ask():
        return await client.ask_text(prompt.system, user, inline_schema(ActionReply), max_tokens=s.action.max_tokens,
                                     name="action")

    r = await ask_checked(ask, parse_action)
    cost = gemini_cost(s, r.tokens_in, r.tokens_out) if vision == "gemini" else 0.0
    if r.value is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic({"inputs": inputs, "action": r.value, "attempts": r.attempts, "tokens_in": r.tokens_in,
                           "tokens_out": r.tokens_out, "cost_usd": cost}, path)
    return Action(r.value, cost, r.tokens_in, r.tokens_out, False)
