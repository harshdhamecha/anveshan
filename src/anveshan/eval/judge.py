"""Caption judge: does a set of caption events describe one UCA sentence? (yes/no + diagnostics)

Used by judge selection (anveshan.eval.judge_select) and, later, by the caption-recall eval.

Design:
- `Judge` is a small protocol (`judge(item, run_tag) -> JudgeResult`). `AnthropicJudge` is the
  only implementation; an OpenAI judge would be one more class plus a branch in `make_judge`.
- Reliable JSON: the request carries a JSON schema in `output_config.format` (structured outputs),
  so the API constrains decoding to the schema. Forced tool use is not an option: Sonnet 5.5 rejects
  forced `tool_choice`. We call `messages.create` (not `messages.parse`) and validate ourselves,
  so the raw text is kept even when it fails validation. Our own checks add what a JSON schema
  can't say (e.g. "the _ok fields are null exactly when described is false").
- Sampling: Haiku 5.5 and Sonnet 5.5 reject non-default temperature (the SDK no longer even
  exposes the parameter), so calls use the model's default sampling. The self-consistency run
  measures how much that matters.
- No thinking: Haiku takes `thinking: disabled`, Sonnet only `between_tools` (per-model config).
- Prompt caching: the fixed system part carries `cache_control`; it is above the 512-token
  minimum for these models, so every call after the first reads it at ~0.1x the input price.
- Result cache: one JSON file per (model, prompt version + hash, request settings, item content,
  run tag). The run tag lets a second run bypass the first run's answers on purpose.
"""

from __future__ import annotations

import concurrent.futures as cf
import copy
import hashlib
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from anveshan.config import ROOT, JudgeModelSettings, JudgeSettings, Settings

log = logging.getLogger(__name__)
PROMPT_DIR = ROOT / "docs" / "prompts"
SCHEMA_VERSION = 1  # bump when JudgeOutput or validate_output changes; part of the cache key
MAX_ATTEMPTS = 2  # one try + one retry on invalid output (API errors are retried by the SDK)


# ---------------------------------------------------------------- output schema


class JudgeOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    described: bool
    matched_event: int | None
    actor_ok: bool | None
    action_ok: bool | None
    object_ok: bool | None
    reason: str


def output_schema() -> dict:
    """JSON schema for output_config.format, in the shape the API accepts.

    `anthropic.transform_schema` is the SDK's own converter (what `messages.parse` uses): it inlines
    references, sets additionalProperties false and moves unsupported constraints into descriptions.
    """
    from anthropic import transform_schema

    return transform_schema(JudgeOutput)


def validate_output(out: JudgeOutput, n_events: int) -> None:
    """Rules the schema can't express. Raises ValueError. The 25-word limit on `reason` is not
    enforced (it is a style request; a long reason does not make the yes/no answer wrong)."""
    oks = (out.actor_ok, out.action_ok, out.object_ok)
    if out.described:
        if out.matched_event is None or not 1 <= out.matched_event <= n_events:
            raise ValueError(f"described=true needs matched_event in 1..{n_events}, got {out.matched_event}")
        if any(v is None for v in oks):
            raise ValueError("described=true needs actor_ok/action_ok/object_ok to be true/false")
    else:
        if out.matched_event is not None or any(v is not None for v in oks):
            raise ValueError("described=false needs matched_event and the _ok fields to be null")


# ---------------------------------------------------------------- prompt


@dataclass(frozen=True)
class JudgePrompt:
    version: int
    system: str  # sent verbatim (cached)
    user: str  # placeholders {start} {end} {sentence} {captions}
    sha256: str

    def render_user(self, item: JudgeItem) -> str:
        return self.user.format(start=fmt_ref_time(item.start), end=fmt_ref_time(item.end),
                                sentence=item.sentence, captions=item.captions)


def _section(text: str, name: str) -> str:
    m = re.search(rf"^## {name}\s*$(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    if not m:
        raise ValueError(f"prompt file has no '## {name}' section")
    return m.group(1).strip()


def load_prompt(version: int, prompt_dir: Path = PROMPT_DIR) -> JudgePrompt:
    text = (prompt_dir / f"judge_v{version}.md").read_text()
    return JudgePrompt(version, _section(text, "system"), _section(text, "user"),
                       hashlib.sha256(text.encode()).hexdigest())


# ---------------------------------------------------------------- items and caption formatting


def fmt_clock(t: float) -> str:
    """mm:ss (window bounds)."""
    t = max(0.0, t)
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def fmt_ref_time(t: float) -> str:
    """mm:ss.s (UCA times have one decimal)."""
    t = max(0.0, t)
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def format_captions(windows: list[dict]) -> tuple[str, int]:
    """Caption text exactly as the judge (and the labeller) sees it, and the number of events.

    windows: in time order, each {"start", "end", "status", "scene", "events": [{who, action,
    objects, where, phase}, ...]}. Events are numbered 1..N across all windows so the judge can
    point at one with `matched_event`. A failed window says so (it is not "no events").
    """
    lines, n = [], 0
    for w in windows:
        span = f"{fmt_clock(w['start'])}–{fmt_clock(w['end'])}"
        if w["status"] != "ok":
            lines.append(f"Window {span} — (captioning failed)")
            continue
        lines.append(f"Window {span} — scene: {w.get('scene') or '(none)'}")
        if not w["events"]:
            lines.append("(no events)")
        for e in w["events"]:
            n += 1
            objs = ", ".join(e["objects"]) if e["objects"] else "none"
            lines.append(f"{n}. [window {span}, {e['phase']}] {e['who']} — {e['action']} — {objs} — {e['where']}")
    return "\n".join(lines), n


@dataclass(frozen=True)
class JudgeItem:
    item_id: str
    sentence: str
    start: float
    end: float
    captions: str  # output of format_captions
    n_events: int

    def content(self) -> dict:
        """What the judge sees; the cache key hashes this (not the item id), so the same content
        is never judged twice, e.g. by the later recall eval."""
        return {"sentence": self.sentence, "start": self.start, "end": self.end, "captions": self.captions}


# ---------------------------------------------------------------- results and cache


@dataclass
class JudgeResult:
    item_id: str
    judge_id: str
    run_tag: str
    key: str
    output: dict | None = None  # JudgeOutput as dict; None on failure
    error: str | None = None
    retries: int = 0
    input_tokens: int = 0  # uncached input (Anthropic's input_tokens excludes cache reads/writes)
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0  # sum over attempts
    cache_hit: bool = False
    attempts: list[dict] = field(default_factory=list)  # per call: raw text, stop reason, usage, error

    @property
    def ok(self) -> bool:
        return self.output is not None

    @property
    def described(self) -> bool | None:
        return None if self.output is None else bool(self.output["described"])


class JudgeCache:
    """<root>/<model_id>/<key[:2]>/<key>.json. Only final results are stored, and only when the
    model answered (valid, or invalid after the retry); API errors are not cached so a re-run
    tries again."""

    def __init__(self, root: Path):
        self.root = root

    def path(self, model_id: str, key: str) -> Path:
        return self.root / model_id / key[:2] / f"{key}.json"

    def get(self, model_id: str, key: str) -> dict | None:
        try:
            rec = json.loads(self.path(model_id, key).read_text())
        except (OSError, json.JSONDecodeError):
            return None
        return rec if rec.get("key") == key else None

    def put(self, model_id: str, key: str, record: dict) -> None:
        p = self.path(model_id, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.tmp-{os.getpid()}-{threading.get_ident()}")
        tmp.write_text(json.dumps(record, indent=1))
        tmp.replace(p)


def cache_key(inputs: dict) -> str:
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def cost_usd(r: JudgeResult | dict, m: JudgeModelSettings) -> float:
    g = (lambda k: r[k]) if isinstance(r, dict) else (lambda k: getattr(r, k))
    return (g("input_tokens") * m.price_input_per_mtok + g("cache_read_tokens") * m.price_cache_read_per_mtok
            + g("cache_write_tokens") * m.price_cache_write_per_mtok
            + g("output_tokens") * m.price_output_per_mtok) / 1e6


# ---------------------------------------------------------------- judges


class Judge(Protocol):
    judge_id: str

    def judge(self, item: JudgeItem, *, run_tag: str = "") -> JudgeResult: ...


class AnthropicJudge:
    def __init__(self, model: JudgeModelSettings, cfg: JudgeSettings, prompt: JudgePrompt, client,
                 cache: JudgeCache | None):
        self.model, self.cfg, self.prompt, self.client, self.cache = model, cfg, prompt, client, cache
        self.judge_id = model.id
        self._schema = output_schema()

    def request_settings(self) -> dict:
        return {"max_tokens": self.cfg.max_tokens, "effort": self.cfg.effort,
                "thinking": self.model.thinking, "schema_version": SCHEMA_VERSION}

    def key(self, item: JudgeItem, run_tag: str) -> str:
        return cache_key({"model_id": self.model.id, "prompt_version": self.prompt.version,
                          "prompt_sha256": self.prompt.sha256, "request": self.request_settings(),
                          "item": item.content(), "run_tag": run_tag})

    def _request(self, item: JudgeItem) -> dict:
        return {
            "model": self.model.id,
            "max_tokens": self.cfg.max_tokens,
            # cache_control on the (fixed) system block: the prefix up to here is cached
            "system": [{"type": "text", "text": self.prompt.system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": self.prompt.render_user(item)}],
            "thinking": {"type": self.model.thinking},
            "output_config": {"effort": self.cfg.effort,
                              "format": {"type": "json_schema", "schema": copy.deepcopy(self._schema)}},
        }

    def judge(self, item: JudgeItem, *, run_tag: str = "") -> JudgeResult:
        key = self.key(item, run_tag)
        if self.cache is not None and (rec := self.cache.get(self.model.id, key)):
            res = JudgeResult(**{k: v for k, v in rec.items() if k in JudgeResult.__dataclass_fields__})
            res.item_id, res.run_tag, res.cache_hit = item.item_id, run_tag, True
            return res
        import anthropic

        res = JudgeResult(item.item_id, self.model.id, run_tag, key)
        api_error = False
        for attempt in range(MAX_ATTEMPTS):
            res.retries = attempt
            t0 = time.perf_counter()
            try:
                msg = self.client.messages.create(**self._request(item))
            except anthropic.APIError as e:  # SDK already retried 429/5xx/connection errors
                res.latency_s += time.perf_counter() - t0
                res.error = f"api error: {type(e).__name__}: {e}"
                res.attempts.append({"error": res.error})
                api_error = True
                break
            dt = time.perf_counter() - t0
            res.latency_s += dt
            u = msg.usage
            res.input_tokens += u.input_tokens or 0
            res.cache_read_tokens += u.cache_read_input_tokens or 0
            res.cache_write_tokens += u.cache_creation_input_tokens or 0
            res.output_tokens += u.output_tokens or 0
            text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
            att = {"raw_text": text, "stop_reason": msg.stop_reason, "latency_s": round(dt, 3),
                   "usage": {"input": u.input_tokens, "cache_read": u.cache_read_input_tokens,
                             "cache_write": u.cache_creation_input_tokens, "output": u.output_tokens},
                   "request_id": getattr(msg, "_request_id", None)}
            try:
                if msg.stop_reason != "end_turn":
                    # max_tokens: truncated JSON; refusal: no answer. Both are invalid outputs.
                    raise ValueError(f"stop_reason={msg.stop_reason}")
                out = JudgeOutput.model_validate_json(text)
                validate_output(out, item.n_events)
            except (ValidationError, ValueError) as e:
                att["error"] = f"invalid output: {str(e)[:300]}"
                res.attempts.append(att)
                res.error = att["error"]
                continue
            res.attempts.append(att)
            res.output, res.error = out.model_dump(), None
            break
        if self.cache is not None and not api_error:
            self.cache.put(self.model.id, key, asdict(res))
        return res


def make_client(settings: Settings, provider: str):
    """API client for a provider. The key comes from .env and is passed directly, never logged."""
    if provider == "anthropic":
        import anthropic

        key = settings.anthropic_api_key
        if key is None or not key.get_secret_value():
            raise SystemExit("ANTHROPIC_API_KEY is not set in .env")
        cfg = settings.judge
        return anthropic.Anthropic(api_key=key.get_secret_value(), max_retries=cfg.max_retries,
                                   timeout=cfg.timeout_s)
    raise ValueError(f"unknown judge provider {provider!r}")


def make_judge(settings: Settings, model_key: str | None = None, client=None, use_cache: bool = True) -> Judge:
    """Judge for one entry of judge.models (by id or label; default judge.selected).
    `client` is injectable for tests."""
    cfg = settings.judge
    if cfg is None:
        raise SystemExit("no `judge:` section in the config")
    key = model_key or cfg.selected
    if key is None:
        raise SystemExit("no judge given and judge.selected is not set")
    m = cfg.model(key)
    prompt = load_prompt(cfg.prompt_version)
    cache = JudgeCache(settings.paths.judge / "cache") if use_cache else None
    if m.provider == "anthropic":
        return AnthropicJudge(m, cfg, prompt, client or make_client(settings, m.provider), cache)
    raise ValueError(f"unknown judge provider {m.provider!r}")


def judge_all(judge: Judge, items: list[JudgeItem], *, run_tag: str = "", concurrency: int = 8,
              progress: Callable[[JudgeResult], None] | None = None) -> list[JudgeResult]:
    """Judge items in parallel threads (the SDK client is thread-safe); results in item order."""
    out: dict[str, JudgeResult] = {}
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(judge.judge, it, run_tag=run_tag): it for it in items}
        for f in cf.as_completed(futs):
            r = f.result()
            out[r.item_id] = r
            if progress:
                progress(r)
    return [out[it.item_id] for it in items]
