"""Model clients behind one interface: `await client.caption(clip_bytes, system, user)`.

Adding a model means adding one class with `tag`, `model_id`, `request_settings()`, `check()`,
`ask_video()` and `ask_text()`. Clients only transport; validation and the retry-on-invalid live in
the callers (the caption runner, anveshan.tools.zoom).

- `caption(clip, system, user)`: Stage 2's call, unchanged (the caption schema, captioning.fps and
  captioning.max_tokens). It is a thin wrapper over `ask_video`, so Stage 2 requests and cache keys stay
  exactly as they were.
- `ask_video(clip, system, user, schema, fps, ...)`: any JSON schema; zoom_in uses it.
- `ask_text(system, user, schema, ...)`: text only (the Stage 5a G3 captions-only arm).
"""

import base64
import time
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from anveshan.caption.schema import json_schema
from anveshan.config import CaptioningSettings, Settings


@dataclass
class RawResponse:
    text: str | None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    finish_reason: str | None = None
    truncated: bool = False  # hit the output token cap: recorded as a failure, never parsed
    latency_s: float = 0.0
    extra: dict = field(default_factory=dict)


class CaptionClient(Protocol):
    tag: str
    model_id: str

    def request_settings(self) -> dict: ...  # everything that changes the output -> cache key
    async def check(self) -> dict: ...  # fail fast if the model isn't reachable; returns server info
    async def caption(self, clip: bytes, system: str, user: str) -> RawResponse: ...
    async def ask_video(self, clip: bytes, system: str, user: str, schema: dict, fps: float, *,
                        max_tokens: int | None = None, name: str = "caption",
                        media_resolution: str | None = None) -> RawResponse: ...
    async def ask_text(self, system: str, user: str, schema: dict, *, max_tokens: int | None = None,
                       name: str = "answer") -> RawResponse: ...


class ModelUnavailable(RuntimeError):
    pass


class QwenVllmClient:
    """Qwen3-VL served by vLLM (OpenAI-compatible), clip sent inline as a base64 data URL.

    Frames: vLLM's Qwen3-VL loader resamples a video to its default 2 fps and the server rejects
    per-request media_io_kwargs / mm_processor_kwargs. A clip whose playback rate is 2 fps is
    therefore used frame for frame (probe: prompt tokens 187/363/715/1425 for 4/8/16/32 frames).
    `server_video_fps` records that default; the runner refuses captioning.fps != it.
    """

    def __init__(self, cfg: CaptioningSettings):
        from openai import AsyncOpenAI

        self.cfg = cfg
        self.q = cfg.qwen
        self.tag, self.model_id = self.q.tag, self.q.model
        # the vLLM server has no auth; the client library requires some key
        self.client = AsyncOpenAI(base_url=self.q.base_url, api_key="EMPTY", timeout=self.q.timeout_s,
                                  max_retries=2)
        self.schema = json_schema(cfg.max_events)

    def request_settings(self) -> dict:
        return {"model": self.model_id, "sampling": dict(self.q.sampling), "max_tokens": self.cfg.max_tokens,
                "server_video_fps": self.q.server_video_fps, "response_format": "json_schema",
                "max_whitespace_run": self.q.max_whitespace_run}

    async def check(self) -> dict:
        base = self.q.base_url.rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=5) as h:
                models = (await h.get(f"{base}/models")).json()
                root = base.removesuffix("/v1")
                ver = (await h.get(f"{root}/version")).json().get("version")
        except (httpx.HTTPError, ValueError) as e:
            raise ModelUnavailable(f"vLLM not reachable at {base} ({e}); start it with `serving/serve.sh vl8b`") from e
        served = [m["id"] for m in models.get("data", [])]
        if self.model_id not in served:
            raise ModelUnavailable(f"vLLM serves {served}, expected {self.model_id}; "
                                   "restart it with `serving/serve.sh vl8b`")
        max_len = next(m.get("max_model_len") for m in models["data"] if m["id"] == self.model_id)
        return {"vllm_version": ver, "served_models": served, "max_model_len": max_len}

    async def caption(self, clip: bytes, system: str, user: str) -> RawResponse:
        return await self.ask_video(clip, system, user, self.schema, self.q.server_video_fps)

    async def ask_video(self, clip: bytes, system: str, user: str, schema: dict, fps: float, *,
                        max_tokens: int | None = None, name: str = "caption",
                        media_resolution: str | None = None) -> RawResponse:
        """`fps` must be the clip's playback rate and equal server_video_fps: vLLM resamples every video to
        that rate, so a clip played at another rate would lose or repeat frames. media_resolution is
        Gemini's and is ignored here."""
        if abs(fps - self.q.server_video_fps) > 1e-9:
            raise ValueError(f"Qwen clips must play at server_video_fps={self.q.server_video_fps:g}, got {fps:g}")
        url = "data:video/mp4;base64," + base64.b64encode(clip).decode()
        content = [{"type": "video_url", "video_url": {"url": url}}, {"type": "text", "text": user}]
        return await self._chat(system, content, schema, max_tokens or self.cfg.max_tokens, name)

    async def ask_text(self, system: str, user: str, schema: dict, *, max_tokens: int | None = None,
                       name: str = "answer") -> RawResponse:
        return await self._chat(system, user, schema, max_tokens or self.cfg.max_tokens, name)

    async def _chat(self, system: str, content, schema: dict, max_tokens: int, name: str) -> RawResponse:
        t0 = time.perf_counter()
        stream = await self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            max_tokens=max_tokens,
            response_format={"type": "json_schema",
                             "json_schema": {"name": name, "schema": schema, "strict": True}},
            stream=True, stream_options={"include_usage": True},
            **self.q.sampling,
        )
        try:
            raw = await read_stream(stream, self.q.max_whitespace_run)
        finally:
            await stream.close()  # on an abort this disconnects, and vLLM stops generating
        raw.latency_s = time.perf_counter() - t0
        return raw


WHITESPACE_ABORT = "whitespace_run"


async def read_stream(chunks, max_whitespace_run: int) -> RawResponse:
    """Collect a streamed chat completion; stop early on a run of whitespace.

    vLLM's JSON grammar allows unlimited whitespace between tokens, and Qwen sometimes emits
    nothing but whitespace until max_tokens (~1 in 6 tries on some windows, 20+ s each). A run of
    `max_whitespace_run` whitespace characters never occurs in valid output, so the attempt is
    abandoned and marked truncated: the runner records it as invalid and retries once. Banning
    whitespace server-side instead (xgrammar disable_any_whitespace) made Qwen return empty
    event lists for every window, so it is not used.
    """
    parts: list[str] = []
    run = n_chunks = 0
    finish = usage = None
    async for ch in chunks:
        if ch.usage is not None:
            usage = ch.usage
        if not ch.choices:
            continue
        c = ch.choices[0]
        delta = c.delta.content or ""
        if delta:
            n_chunks += 1
            parts.append(delta)
            stripped = delta.rstrip()
            run = run + len(delta) if not stripped else len(delta) - len(stripped)
            if run >= max_whitespace_run:
                finish = WHITESPACE_ABORT
                break
        if c.finish_reason:
            finish = c.finish_reason
    text = "".join(parts)
    if finish == WHITESPACE_ABORT:
        # no usage chunk arrives after an abort; vLLM streams about one token per chunk
        return RawResponse(text=text, output_tokens=n_chunks, finish_reason=finish, truncated=True,
                           extra={"output_tokens_estimated": True})
    return RawResponse(
        text=text or None, prompt_tokens=usage.prompt_tokens if usage else None,
        output_tokens=usage.completion_tokens if usage else n_chunks, finish_reason=finish,
        truncated=finish == "length",
    )


RETRY_STATUS = [408, 429, 500, 502, 503, 504]


class GeminiClient:
    """Gemini through google-genai, clip sent inline with VideoMetadata(fps=captioning.fps).

    Frames: without fps metadata the API samples 1 fps (probe: 504 video tokens for a 16-frame
    clip = 8 frames); with fps=2 it uses all 16 (1008 tokens = 16 x 63 at MEDIA_RESOLUTION_LOW).
    Backoff on 429/5xx uses the SDK's own retry (exponential with jitter).
    """

    def __init__(self, cfg: CaptioningSettings, settings: Settings):
        from google import genai
        from google.genai import types as T

        if settings.gemini_api_key is None:
            raise ModelUnavailable("GEMINI_API_KEY is not set in .env")
        self.cfg, self.g, self.T = cfg, cfg.gemini, T
        self.tag, self.model_id = self.g.tag, self.g.model
        retry = T.HttpRetryOptions(attempts=self.g.max_retries + 1, initial_delay=self.g.backoff_base_s,
                                   exp_base=2, jitter=1, http_status_codes=RETRY_STATUS)
        self.client = genai.Client(
            api_key=settings.gemini_api_key.get_secret_value(),
            http_options=T.HttpOptions(timeout=int(self.g.timeout_s * 1000), retry_options=retry),
        )
        self.schema = json_schema(cfg.max_events)
        tc = (T.ThinkingConfig(thinking_budget=self.g.thinking_budget) if self.g.thinking_budget is not None
              else T.ThinkingConfig(thinking_level=self.g.thinking_level))
        self.base_config = {
            "media_resolution": self.g.media_resolution, "thinking_config": tc,
            "max_output_tokens": self.cfg.max_tokens, "response_mime_type": "application/json",
            "response_json_schema": self.schema,
        }

    def request_settings(self) -> dict:
        return {"model": self.model_id, "media_resolution": self.g.media_resolution,
                "thinking_budget": self.g.thinking_budget, "thinking_level": self.g.thinking_level,
                "max_tokens": self.cfg.max_tokens, "video_fps": self.cfg.fps,
                "sampling": "api defaults", "response_format": "response_json_schema"}

    async def check(self) -> dict:
        try:
            m = await self.client.aio.models.get(model=self.model_id)
        except Exception as e:
            raise ModelUnavailable(f"Gemini model {self.model_id} not available: {e}") from e
        return {"gemini_model": m.name, "gemini_version": m.version}

    async def caption(self, clip: bytes, system: str, user: str) -> RawResponse:
        return await self.ask_video(clip, system, user, self.schema, self.cfg.fps)

    def call_config(self, schema: dict, *, max_tokens: int | None = None,
                    media_resolution: str | None = None) -> dict:
        """Stage 2's base_config with this call's schema, output cap and media resolution."""
        out = dict(self.base_config, response_json_schema=schema)
        if max_tokens is not None:
            out["max_output_tokens"] = max_tokens
        if media_resolution is not None:
            out["media_resolution"] = media_resolution
        return out

    async def ask_video(self, clip: bytes, system: str, user: str, schema: dict, fps: float, *,
                        max_tokens: int | None = None, name: str = "caption",
                        media_resolution: str | None = None) -> RawResponse:
        """`fps` is the clip's playback rate: with VideoMetadata(fps) equal to it, Gemini keeps every frame."""
        T = self.T
        parts = [T.Part(inline_data=T.Blob(data=clip, mime_type="video/mp4"),
                        video_metadata=T.VideoMetadata(fps=fps)),
                 T.Part(text=user)]
        return await self._generate(system, parts, self.call_config(schema, max_tokens=max_tokens,
                                                                     media_resolution=media_resolution))

    async def ask_images(self, images: list[tuple[str, bytes]], system: str, user: str, schema: dict, *,
                         max_tokens: int | None = None, media_resolution: str | None = None) -> RawResponse:
        """JPEG pictures in order, each with its label as text before it (find_boundaries' `labelled` frames)."""
        T = self.T
        parts = []
        for label, jpeg in images:
            parts += [T.Part(text=label), T.Part(inline_data=T.Blob(data=jpeg, mime_type="image/jpeg"))]
        return await self._generate(system, [*parts, T.Part(text=user)],
                                    self.call_config(schema, max_tokens=max_tokens, media_resolution=media_resolution))

    async def ask_text(self, system: str, user: str, schema: dict, *, max_tokens: int | None = None,
                       name: str = "answer") -> RawResponse:
        cfg = self.call_config(schema, max_tokens=max_tokens)
        cfg.pop("media_resolution")  # no media in the request
        return await self._generate(system, [self.T.Part(text=user)], cfg)

    async def _generate(self, system: str, parts: list, config: dict) -> RawResponse:
        T = self.T
        t0 = time.perf_counter()
        r = await self.client.aio.models.generate_content(
            model=self.model_id, contents=[T.Content(role="user", parts=parts)],
            config=T.GenerateContentConfig(system_instruction=system, **config),
        )
        u = r.usage_metadata
        cand = r.candidates[0] if r.candidates else None
        fr = cand.finish_reason.value if cand and cand.finish_reason else None
        video_tokens = next((d.token_count for d in (u.prompt_tokens_details or [])
                             if str(d.modality).endswith("VIDEO")), None) if u else None
        return RawResponse(
            text=r.text, prompt_tokens=u.prompt_token_count if u else None,
            output_tokens=u.candidates_token_count if u else None,
            thinking_tokens=(u.thoughts_token_count or 0) if u else None,
            finish_reason=fr, truncated=fr == "MAX_TOKENS", latency_s=time.perf_counter() - t0,
            extra={"video_tokens": video_tokens,
                   "block_reason": str(r.prompt_feedback.block_reason) if r.prompt_feedback else None},
        )


def make_client(model: str, settings: Settings) -> CaptionClient:
    cfg = settings.captioning
    if model == "qwen":
        return QwenVllmClient(cfg)
    if model == "gemini":
        return GeminiClient(cfg, settings)
    raise ValueError(f"unknown model {model!r}; expected qwen or gemini")
