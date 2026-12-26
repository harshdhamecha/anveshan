"""LangSmith traces of eval runs (Stage 7a): a copy for looking at, within the free plan.

The full copy of every trace is on disk (traces.jsonl), so nothing here may change or stop a run once it has
started: errors are counted and reported, never raised.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path

from langsmith import Client, trace, tracing_context, uuid7

from anveshan.config import Settings

log = logging.getLogger("anveshan.eval.langsmith")


class LangSmithUnavailable(RuntimeError):
    pass


def month_utc() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m")


def sent_this_month(answers_root: Path) -> int:
    """Traces that earlier runs sent this month, from their answers.jsonl."""
    month, n = month_utc(), 0
    for f in answers_root.glob("**/answers.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            n += bool(r.get("langsmith_run_id")) and r["at"].startswith(month)
    return n


def pick_traced(ids: list[str], room: int) -> set[str]:
    """Which questions go to LangSmith when not all fit: always the same ones first, so the traces of
    different systems can be compared question by question."""
    return set(sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())[:max(room, 0)])


class LangSmithTraces:
    """`client` None = off: `question` then yields a run that is never sent."""

    def __init__(self, s: Settings, client: Client | None, metadata: dict, traced: set[str]):
        self.cfg, self.client, self.metadata, self.traced = s.langsmith, client, metadata, traced
        self.errors: list[str] = []
        self.sent: list[str] = []

    @classmethod
    def connect(cls, s: Settings, metadata: dict, traced: set[str]) -> LangSmithTraces:
        """Checks the key by sending one small trace, before the first question."""
        if s.langsmith_api_key is None:
            raise LangSmithUnavailable("LANGSMITH_API_KEY is not set in .env")
        self = cls(s, None, metadata, traced)
        self.client = Client(api_url=s.langsmith.endpoint, api_key=s.langsmith_api_key.get_secret_value(),
                             tracing_error_callback=lambda e: self.errors.append(str(e)))
        with tracing_context(enabled=True, client=self.client), \
                trace("connection check", project_name=s.langsmith.project, client=self.client) as run:
            run.end(outputs={"ok": True})
        self.client.flush(timeout=s.langsmith.flush_timeout_s)
        if self.errors:
            raise LangSmithUnavailable(f"LangSmith at {s.langsmith.endpoint} refused a test trace: {self.errors[0][:200]}")
        return self

    @contextmanager
    def question(self, q: dict):
        """One root trace per question. The metadata is for filtering in LangSmith; the model never sees it."""
        on = self.client is not None and q["id"] in self.traced
        run_id = uuid7() if on else None
        meta = self.metadata | {k: q.get(k) for k in ("id", "event_id", "level", "type", "wording", "video")}
        with tracing_context(enabled=on, client=self.client), \
                trace(f"{self.metadata['system']}: {q['type']}", inputs={"question": q["question"]}, metadata=meta,
                      project_name=self.cfg.project, client=self.client, run_id=run_id) as run:
            yield run, str(run_id) if on else None
        if on:
            self.sent.append(str(run_id))

    def finish(self) -> dict:
        """Send what is still queued, then ask LangSmith how many of this run's traces it has."""
        if self.client is None:
            return {"sent": 0, "arrived": 0, "errors": 0}
        arrived = None
        try:
            self.client.flush(timeout=self.cfg.flush_timeout_s)
            for _ in range(5):  # they can take a few seconds to show up
                arrived = sum(1 for i in range(0, len(self.sent), 100)
                              for _r in self.client.list_runs(id=self.sent[i:i + 100]))
                if arrived == len(self.sent):
                    break
                time.sleep(3)
        except Exception as e:  # noqa: BLE001 - tracing must never fail a finished run
            self.errors.append(f"{type(e).__name__}: {e}")
        if self.errors:
            log.warning("LangSmith: %d errors, first: %s", len(self.errors), self.errors[0][:300])
        return {"sent": len(self.sent), "arrived": arrived, "errors": len(self.errors)}
