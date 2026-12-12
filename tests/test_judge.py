"""Caption judge (anveshan.eval.judge): formatting, validation, cache, retry. The Anthropic client
is always mocked; no test calls the real API."""

import json
from types import SimpleNamespace

import pytest

from anveshan.config import JudgeModelSettings, JudgeSettings
from anveshan.eval.judge import (
    AnthropicJudge,
    JudgeCache,
    JudgeItem,
    JudgeOutput,
    cost_usd,
    format_captions,
    load_prompt,
    output_schema,
    validate_output,
)

YES = json.dumps({"described": True, "matched_event": 1, "actor_ok": True, "action_ok": True,
                  "object_ok": True, "reason": "same action"})
NO = json.dumps({"described": False, "matched_event": None, "actor_ok": None, "action_ok": None,
                 "object_ok": None, "reason": "nothing similar"})
BAD_JSON = '{"described": tru'
INCONSISTENT = json.dumps({"described": False, "matched_event": 2, "actor_ok": None, "action_ok": None,
                           "object_ok": None, "reason": "x"})


def msg(text, stop="end_turn", inp=100, read=900, write=0, out=40):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop,
                           usage=SimpleNamespace(input_tokens=inp, cache_read_input_tokens=read,
                                                 cache_creation_input_tokens=write, output_tokens=out))


class FakeClient:
    """Returns the queued texts in order and records every request."""

    def __init__(self, *texts):
        self.queue = list(texts)
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        t = self.queue.pop(0)
        return t if isinstance(t, SimpleNamespace) else msg(t)


MODEL = JudgeModelSettings(id="claude-test", label="test", thinking="disabled", price_input_per_mtok=1.0,
                           price_output_per_mtok=5.0, price_cache_read_per_mtok=0.1, price_cache_write_per_mtok=1.25)
CFG = JudgeSettings(models=[MODEL])
ITEM = JudgeItem("abc12345", "A man hits a car with a stick.", 19.2, 22.0,
                 "Window 00:18–00:26 — scene: a car park\n1. [window 00:18–00:26, early] man — hits the car — stick — car park", 1)


def make(client, tmp_path, cache=True):
    return AnthropicJudge(MODEL, CFG, load_prompt(1), client, JudgeCache(tmp_path) if cache else None)


def test_format_captions_numbering_failed_and_empty_windows():
    ev = {"who": "man", "action": "runs", "objects": [], "where": "street", "phase": "late"}
    text, n = format_captions([
        {"start": 36, "end": 44, "status": "ok", "scene": "a street", "events": [ev, {**ev, "objects": ["bag", "phone"]}]},
        {"start": 42, "end": 50, "status": "ok", "scene": "a street", "events": []},
        {"start": 48, "end": 56, "status": "failed", "scene": None, "events": []},
        {"start": 54, "end": 62, "status": "ok", "scene": "a street", "events": [ev]},
    ])
    assert n == 3
    assert "1. [window 00:36–00:44, late] man — runs — none — street" in text
    assert "2. [window 00:36–00:44, late] man — runs — bag, phone — street" in text
    assert "(no events)" in text and "Window 00:48–00:56 — (captioning failed)" in text
    assert "3. [window 00:54–01:02, late]" in text


def test_validate_output_rules():
    validate_output(JudgeOutput.model_validate_json(YES), 1)
    validate_output(JudgeOutput.model_validate_json(NO), 1)
    with pytest.raises(ValueError):
        validate_output(JudgeOutput.model_validate_json(INCONSISTENT), 3)
    with pytest.raises(ValueError):  # matched event out of range
        validate_output(JudgeOutput.model_validate_json(YES.replace('"matched_event": 1', '"matched_event": 4')), 3)
    with pytest.raises(ValueError):  # described but _ok missing
        validate_output(JudgeOutput.model_validate_json(YES.replace('"actor_ok": true', '"actor_ok": null')), 1)


def test_schema_is_strict_and_nullable():
    s = output_schema()
    assert s["additionalProperties"] is False
    assert set(s["required"]) == set(JudgeOutput.model_fields)
    assert {"type": "null"} in s["properties"]["matched_event"]["anyOf"]


def test_prompt_system_is_static_and_long_enough_to_cache():
    p = load_prompt(1)
    assert "{" not in p.system.split("Example A")[0]  # no placeholders in the cached part
    assert '"Described" means at least one caption event' in p.system
    assert len(p.system) / 4 > 512  # rough token estimate above the 512-token caching minimum
    u = p.render_user(ITEM)
    assert "REFERENCE (00:19.2–00:22.0): A man hits a car with a stick." in u and ITEM.captions in u


def test_request_shape(tmp_path):
    c = FakeClient(YES)
    r = make(c, tmp_path).judge(ITEM)
    assert r.ok and r.described is True and r.retries == 0
    req = c.calls[0]
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert req["thinking"] == {"type": "disabled"}
    assert req["output_config"]["effort"] == "medium"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in req
    assert r.input_tokens == 100 and r.cache_read_tokens == 900 and r.output_tokens == 40


def test_cache_hit_skips_client_and_run_tag_bypasses(tmp_path):
    c = FakeClient(YES, NO)
    j = make(c, tmp_path)
    j.judge(ITEM)
    hit = j.judge(ITEM)
    assert hit.cache_hit and len(c.calls) == 1 and hit.described is True
    r2 = j.judge(ITEM, run_tag="r2")  # self-consistency run: never reuses run 1's answer
    assert not r2.cache_hit and len(c.calls) == 2 and r2.described is False
    assert j.judge(ITEM, run_tag="r2").cache_hit and len(c.calls) == 2


def test_cache_key_ignores_item_id(tmp_path):
    j = make(FakeClient(), tmp_path)
    other = JudgeItem("zzz", ITEM.sentence, ITEM.start, ITEM.end, ITEM.captions, ITEM.n_events)
    assert j.key(ITEM, "") == j.key(other, "") != j.key(ITEM, "r2")


@pytest.mark.parametrize("bad", [BAD_JSON, INCONSISTENT, msg(YES, stop="max_tokens"), msg("", stop="refusal")])
def test_invalid_output_retried_once_then_recorded(tmp_path, bad):
    c = FakeClient(bad, bad, YES)
    r = make(c, tmp_path).judge(ITEM)
    assert len(c.calls) == 2  # exactly one retry; the third queued answer is never requested
    assert not r.ok and r.error.startswith("invalid output") and r.retries == 1 and len(r.attempts) == 2


def test_invalid_then_valid(tmp_path):
    c = FakeClient(BAD_JSON, YES)
    r = make(c, tmp_path).judge(ITEM)
    assert r.ok and r.retries == 1 and len(c.calls) == 2 and r.output_tokens == 80


def test_cost():
    r = {"input_tokens": 1_000_000, "cache_read_tokens": 1_000_000, "cache_write_tokens": 0, "output_tokens": 100_000}
    assert cost_usd(r, MODEL) == pytest.approx(1.0 + 0.1 + 0.5)


def test_selected_judge_is_validated_and_used_by_default():
    import pytest as _pytest

    from anveshan.config import JudgeSettings, load_settings
    from anveshan.eval.judge import make_judge

    s = load_settings()
    j = make_judge(s, client=object(), use_cache=False)  # no key: judge.selected
    assert j.model.id == s.judge.model(s.judge.selected).id
    bad = s.judge.model_dump() | {"selected": "no-such-judge"}
    with _pytest.raises(ValueError):
        JudgeSettings.model_validate(bad)
