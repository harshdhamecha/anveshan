"""Stage 5a client change: caption() must send exactly what Stage 2 sent (so caption cache keys and outputs
are unchanged), and ask_video / ask_text must carry their own schema. No network: fake transports."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from anveshan.caption.cache import cache_key, key_inputs
from anveshan.caption.clients import GeminiClient, QwenVllmClient, make_client
from anveshan.caption.schema import json_schema
from anveshan.config import load_settings

S = load_settings().model_copy(update={"gemini_api_key": SecretStr("test-key")})

# request_settings() as Stage 2 recorded them (snapshot taken before the Stage 5a change)
QWEN_RS = {"max_tokens": 768, "max_whitespace_run": 64, "model": "Qwen/Qwen3-VL-8B-Instruct-FP8",
           "response_format": "json_schema", "sampling": {}, "server_video_fps": 2.0}
GEMINI_RS = {"max_tokens": 768, "media_resolution": "MEDIA_RESOLUTION_LOW", "model": "gemini-3.8-flash",
             "response_format": "response_json_schema", "sampling": "api defaults", "thinking_budget": 0,
             "thinking_level": None, "video_fps": 2.0}


def test_request_settings_unchanged():
    assert make_client("qwen", S).request_settings() == QWEN_RS
    assert make_client("gemini", S).request_settings() == GEMINI_RS


def test_caption_cache_key_unchanged():
    meta = {"video_sha256": "ab" * 32, "start": 6.0, "end": 14.0, "fps": 2.0, "width": 320, "height": 240,
            "crf": 18, "clip_format_version": 1}
    ki = key_inputs(meta, QWEN_RS["model"], 1, "cd" * 32, 5, make_client("qwen", S).request_settings())
    # the key a Stage 2 run computed for these inputs (from the pre-change request_settings snapshot)
    assert cache_key(ki) == cache_key(key_inputs(meta, QWEN_RS["model"], 1, "cd" * 32, 5, QWEN_RS))


class _Stream:
    def __init__(self, text):
        self.chunks = [SimpleNamespace(usage=None, choices=[SimpleNamespace(
            delta=SimpleNamespace(content=text), finish_reason="stop")]),
            SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3), choices=[])]

    def __aiter__(self):
        self._it = iter(self.chunks)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration from None

    async def close(self):
        pass


def _fake_openai(client: QwenVllmClient) -> list[dict]:
    calls = []

    async def create(**kw):
        calls.append(kw)
        return _Stream('{"x": 1}')

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return calls


def test_qwen_caption_request_is_stage2s():
    c = make_client("qwen", S)
    calls = _fake_openai(c)
    raw = asyncio.run(c.caption(b"clip", "SYS", "USER"))
    assert raw.text == '{"x": 1}' and raw.prompt_tokens == 10
    kw = calls[0]
    assert kw["model"] == QWEN_RS["model"] and kw["max_tokens"] == 768 and kw["stream"] is True
    assert kw["response_format"] == {"type": "json_schema", "json_schema": {
        "name": "caption", "schema": json_schema(S.captioning.max_events), "strict": True}}
    assert kw["messages"][0] == {"role": "system", "content": "SYS"}
    assert kw["messages"][1]["content"][0]["type"] == "video_url"
    assert kw["messages"][1]["content"][1] == {"type": "text", "text": "USER"}


def test_qwen_ask_video_and_text_use_their_schema():
    c = make_client("qwen", S)
    calls = _fake_openai(c)
    schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
    asyncio.run(c.ask_video(b"clip", "S", "U", schema, 2.0, max_tokens=50, name="zoom"))
    asyncio.run(c.ask_text("S", "U", schema, max_tokens=60))
    assert calls[0]["response_format"]["json_schema"] == {"name": "zoom", "schema": schema, "strict": True}
    assert calls[0]["max_tokens"] == 50
    assert calls[1]["messages"][1] == {"role": "user", "content": "U"} and calls[1]["max_tokens"] == 60
    with pytest.raises(ValueError, match="server_video_fps"):
        asyncio.run(c.ask_video(b"clip", "S", "U", schema, 4.0))


def _fake_genai(client: GeminiClient) -> list[dict]:
    calls = []

    async def generate_content(**kw):
        calls.append(kw)
        return SimpleNamespace(text='{"x": 1}', usage_metadata=None, candidates=[], prompt_feedback=None)

    client.client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    return calls


def test_gemini_caption_request_is_stage2s():
    c = make_client("gemini", S)
    calls = _fake_genai(c)
    asyncio.run(c.caption(b"clip", "SYS", "USER"))
    cfg = calls[0]["config"]
    for k, v in c.base_config.items():  # every Stage 2 setting is sent unchanged
        got = getattr(cfg, k)
        assert (got.model_dump() if hasattr(got, "model_dump") else got) == (
            v.model_dump() if hasattr(v, "model_dump") else v), k
    assert cfg.system_instruction == "SYS" and cfg.max_output_tokens == 768
    part = calls[0]["contents"][0].parts[0]
    assert part.video_metadata.fps == S.captioning.fps


def test_gemini_ask_video_overrides_only_this_call():
    c = make_client("gemini", S)
    calls = _fake_genai(c)
    schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
    asyncio.run(c.ask_video(b"clip", "S", "U", schema, 4.0, max_tokens=99,
                            media_resolution="MEDIA_RESOLUTION_MEDIUM"))
    asyncio.run(c.ask_text("S", "U", schema))
    cfg = calls[0]["config"]
    assert cfg.response_json_schema == schema and cfg.max_output_tokens == 99
    assert str(cfg.media_resolution).endswith("MEDIUM")
    assert calls[0]["contents"][0].parts[0].video_metadata.fps == 4.0
    assert calls[1]["config"].media_resolution is None
    # base_config itself is untouched
    assert c.base_config["max_output_tokens"] == 768 and c.base_config["media_resolution"] == "MEDIA_RESOLUTION_LOW"
    assert json.dumps(c.base_config["response_json_schema"]) == json.dumps(json_schema(S.captioning.max_events))
