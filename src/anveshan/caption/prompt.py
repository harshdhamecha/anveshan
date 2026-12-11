"""Load the versioned caption prompt (docs/prompts/caption_v<N>.md)."""

import hashlib
import re
from dataclasses import dataclass

from anveshan.config import ROOT

PROMPT_DIR = ROOT / "docs" / "prompts"


@dataclass(frozen=True)
class PromptTemplate:
    version: int
    system: str  # contains {max_events}
    user: str  # contains {duration}
    sha256: str  # of the file, recorded so an accidental in-place edit is detectable

    def render(self, max_events: int, duration: float) -> tuple[str, str]:
        return self.system.format(max_events=max_events), self.user.format(duration=duration)


def _section(text: str, name: str) -> str:
    m = re.search(rf"^## {name}\s*$(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    if not m:
        raise ValueError(f"prompt file has no '## {name}' section")
    return m.group(1).strip()


def load_prompt(version: int) -> PromptTemplate:
    path = PROMPT_DIR / f"caption_v{version}.md"
    text = path.read_text()
    return PromptTemplate(version, _section(text, "system"), _section(text, "user"),
                          hashlib.sha256(text.encode()).hexdigest())
