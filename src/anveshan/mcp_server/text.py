"""The MCP server's own text (instructions, the `investigate` prompt, resource descriptions) from
docs/prompts/mcp_v<N>.md, loaded like tools_v<N>.md: `## <name>` sections, numbers in braces from config."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from anveshan.caption.prompt import PROMPT_DIR
from anveshan.config import Settings
from anveshan.tools.prompts import _sections, prompt_values

SECTIONS = ("instructions", "investigate", "investigate_description", "investigate_question", "investigate_video",
            "investigate_video_line", "investigate_no_video_line", "resource_videos", "resource_timeline")


@dataclass(frozen=True)
class McpText:
    version: int
    sha256: str
    values: dict[str, str]
    raw: dict[str, str]  # section -> text as stored ({placeholders} not filled)

    def __getitem__(self, name: str) -> str:
        """A section with the config numbers filled and its lines joined (one paragraph per blank line)."""
        return _flow(self.raw[name].format(**self.values))

    def investigate(self, question: str, video: str | None) -> str:
        """The user message the `investigate` prompt returns. The question is inserted after formatting the
        template, so braces in it are kept as typed."""
        line = (self.raw["investigate_video_line"].replace("{video}", video) if video
                else self.raw["investigate_no_video_line"])
        body = self.raw["investigate"].format(**self.values, question="\0Q\0", video_line=line)
        body = re.sub(r"\n +", " ", body)  # a list item's continuation lines join the item
        return body.replace("\0Q\0", question.strip())


def _flow(text: str) -> str:
    return "\n\n".join(" ".join(p.split()) for p in text.split("\n\n"))


def mcp_values(s: Settings) -> dict[str, str]:
    m = s.mcp
    return {**prompt_values(s), "zoom_max_calls": str(m.zoom.max_calls), "zoom_frame_budget": str(m.zoom.frame_budget)}


def load_mcp_text(s: Settings) -> McpText:
    path = PROMPT_DIR / f"mcp_v{s.mcp.prompt_version}.md"
    raw = path.read_text()
    sec = _sections(raw, "##")
    missing = [k for k in SECTIONS if k not in sec]
    if missing:
        raise ValueError(f"{path.name} has no section(s) {missing}")
    text = McpText(s.mcp.prompt_version, hashlib.sha256(raw.encode()).hexdigest(), mcp_values(s), sec)
    for k in SECTIONS:  # fail at startup, not on the first prompts/get, if a placeholder has no value
        if k not in ("investigate", "investigate_video_line"):  # filled per request
            text[k]
    text.investigate("q", None)
    return text
