# 0003: Frames per window and token budget for captioning

- **Date:** 2026-12-08 (baseline measured), decision pending
- **Status:** Open: decide on Dec 9 before building the indexing pipeline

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

TODO: chosen frames per window, resolution and window length, with the reason.

## Consequences

TODO: projected indexing time per hour of footage, and for the 122 evaluation videos (3.9 hours, see 0004), for each vision model.
