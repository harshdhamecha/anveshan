"""Load the versioned tool prompts from docs/prompts (same layout rule as caption/prompt.py: `## <name>`
sections; a file is never edited in place, a change is a new version).

- tools_v<N>.md: one `## <tool>` section per tool; the text before its first `### ` is the tool description,
  each `### <argument>` is that argument's description. `## _shared` holds argument descriptions used by
  every tool that doesn't give its own (e.g. `video`).
  `[[<tool>:text]]` keeps its text only when that tool is offered too (only_for).
- zoom_v<N>.md, zoom_eval_captions_v<N>.md: `## system` and `## user`.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from anveshan.caption.prompt import PROMPT_DIR


def _sections(text: str, level: str) -> dict[str, str]:
    pat = rf"^{level} (\S[^\n]*?)\s*$(.*?)(?=^{level} |\Z)"
    return {m.group(1).strip(): m.group(2).strip() for m in re.finditer(pat, text, re.MULTILINE | re.DOTALL)}


@dataclass(frozen=True)
class ToolPrompts:
    version: int
    sha256: str
    tools: dict[str, str]  # tool -> description
    args: dict[str, dict[str, str]]  # tool -> argument -> description

    def arg(self, tool: str, name: str) -> str:
        d = self.args.get(tool, {}).get(name) or self.args.get("_shared", {}).get(name)
        if not d:
            raise KeyError(f"tools prompt v{self.version} has no description for {tool}.{name}")
        return d


def only_for(text: str, offered: set[str] | None) -> str:
    """Resolve `[[<tool>:text]]`: the text stays if the tool is offered (None = every tool)."""
    return re.sub(r"\[\[(\w+):(.*?)\]\]", lambda m: m[2] if offered is None or m[1] in offered else "", text, flags=re.DOTALL)


def prompt_values(s) -> dict[str, str]:
    """Config numbers the tool descriptions quote, so the prompt text always matches the settings."""
    g, z, tl = s.captioning.grid, s.tools.zoom, s.tools
    return {k: f"{v:g}" if isinstance(v, float) else str(v) for k, v in {
        "window_s": g.length_s, "stride_s": g.stride_s, "overlap_s": g.length_s - g.stride_s,
        "search_k": tl.search.k, "search_max_k": tl.search.max_k, "timeline_max_events": tl.timeline.max_events,
        "zoom_max_frames": z.max_frames, "zoom_max_fps": float(z.max_fps), "zoom_min_span_s": z.min_span_s,
        "zoom_max_span_s": z.max_span_s, "track_step_s": 1 / s.perception.sample_fps,
        "bounds_max_frames": tl.boundaries.max_frames, "bounds_min_span_s": tl.boundaries.min_span_s,
        "bounds_max_span_s": tl.boundaries.max_span_s, "clip_pad_s": tl.clip.pad_s,
        "zoom_default_region": ("the area where the tracked people are in the span (the whole frame if no one is "
                                "tracked)" if z.default_region == "people" else "the whole frame")}.items()}


def load_tool_prompts(version: int, values: dict[str, str] | None = None, offered: set[str] | None = None) -> ToolPrompts:
    """`values` fills the {placeholders} (prompt_values(settings)); `offered`: the tools the planner has (only_for).
    The sha256 is of the file as stored."""
    path = PROMPT_DIR / f"tools_v{version}.md"
    raw = path.read_text()
    text = only_for(raw.format(**values) if values is not None else raw, offered)
    tools, args = {}, {}
    for name, body in _sections(text, "##").items():
        head = re.split(r"^### ", body, maxsplit=1, flags=re.MULTILINE)[0].strip()
        args[name] = {k: " ".join(v.split()) for k, v in _sections(body, "###").items()}
        if name != "_shared":
            tools[name] = " ".join(head.split())
    return ToolPrompts(version, hashlib.sha256(raw.encode()).hexdigest(), tools, args)


@dataclass(frozen=True)
class SystemUserPrompt:
    name: str
    version: int
    system: str
    user: str
    sha256: str


def load_system_user(name: str, version: int) -> SystemUserPrompt:
    path = PROMPT_DIR / f"{name}_v{version}.md"
    text = path.read_text()
    sec = _sections(text, "##")
    for k in ("system", "user"):
        if k not in sec:
            raise ValueError(f"{path.name} has no '## {k}' section")
    return SystemUserPrompt(name, version, sec["system"], sec["user"], hashlib.sha256(text.encode()).hexdigest())
