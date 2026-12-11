# 0003: Frames per window and token budget for captioning

- **Date:** 2026-12-08 (baseline measured), closed 2026-12-11
- **Status:** Closed by [0007](0007-captioning-input-and-schema.md)

## Context

Indexing captions each video in short windows (default: 8 s windows, 2 s overlap) with a vision-language model. The number of frames and their resolution per window set:

- the prompt token count, which must fit within the server's `--max-model-len` on a 16 GB GPU,
- the indexing time and cost per hour of footage,
- how well short events (a few seconds) are captured.

## Baseline measurement (Dec 8)

Model: `Qwen/Qwen3-VL-4B-Instruct`, served with vLLM via `serving/serve.sh vl4b` (`--max-model-len 12288`, `--gpu-memory-utilization 0.92`, `--max-num-seqs 16`).

| Clip | Length | Source resolution | Prompt tokens | Output tokens | Total time |
| --- | --- | --- | --- | --- | --- |
| clip10.mp4 | 10s | 320x240 | 908 | 400 | 4.5s |

Quality notes on the description (did it catch the main event? were timestamps right?): 
- Did not return timestamps and thus the output is not reliable.

## Still to measure (Dec 9)

| Config | Frames per 8 s window | Resolution | Prompt tokens | Time per window | Quality notes |
| --- | --- | --- | --- | --- | --- |
| A | TODO | TODO | TODO | TODO | TODO |
| B | TODO | TODO | TODO | TODO | TODO |
| C | TODO | TODO | TODO | TODO | TODO |

Also try `Qwen/Qwen3-VL-8B-Instruct-FP8` (`serve.sh vl8b`, `--max-model-len 8192`) on the same clips.

## Decision

See [0007](0007-captioning-input-and-schema.md): 8 s windows with a 6 s stride, 2 fps (16 frames), native 320×240.
Qwen3-VL-8B-FP8 uses 998 prompt tokens per window, well within `--max-model-len 8192`. The config table above was
not filled in; 0007's probes replace it.

## Consequences

See 0007: 137 s (Qwen) and 294 s (Gemini) of run time per footage hour, which is about 9 and 19 minutes for the
122 eval videos.
