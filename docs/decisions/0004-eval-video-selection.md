# 0004: Selecting the evaluation videos (dev/test split, 10-minute cap)

- **Date:** 2026-12-08 (first selection), 2026-12-09 (Normal dev count and duration cap)
- **Status:** Accepted

## Context

The agent and the plain-RAG baseline are benchmarked on UCA (UCF-Crime Annotations): UCF-Crime
videos with timestamped sentence descriptions. Indexing is the expensive step, since every video is
tracked and captioned on one 16 GB GPU, so the eval set has to be a sample rather than the full test
split.

What is on disk:

- UCA annotations for the train, val and test splits (`data/annotations/uca/`).
- UCF-Crime anomaly videos (`Anomaly-Videos-Part-1..4/`) and `Testing_Normal_Videos/`. Training
  Normal videos Part-2 is not downloaded.

Problems found while selecting:

1. **Normal videos barely overlap with the UCA test annotations.** Of the 104 Normal videos
   annotated in the UCA test split, only 9 (924–933) are in `Testing_Normal_Videos`. The rest
   (534–638) are UCF-Crime *training* Normal videos, which are not on disk.
2. **Some videos are very long:** 15, 17, 20 and two 60-minute clips. In the first selection, the
   6 videos over 10 minutes made up 3.1 of 6.8 hours of footage (about 45%), while the median video
   was 1.1 minutes.

## Decision

Selection is done by `scripts/select_videos.py`, with all settings under `eval.selection` in
`configs/default.yaml` and the raw-data path in `.env` (`UCF_CRIME_SOURCE_DIR`).

- **Pool:** UCA test split, only videos present on disk and **at most 10 minutes long**
  (`max_duration_seconds: 600`, checked against the annotation `duration`).
- **Per category:** 7 anomaly videos at random, or all of them if a category has fewer.
- **Normal (35 videos):**
  - First, every on-disk Normal video annotated in UCA **test or val** (15 under the cap).
  - The rest come from on-disk Normal videos annotated in UCA **train** (20). They are drawn with a
    separate seeded random stream, so this top-up never changes the selection of any other category.
- **Dev/test split:**
  - Normal: 8 dev, all from the test/val-annotated videos.
  - Other categories: 2 dev if more than 5 are selected, otherwise 1.
  - The rest go to test.
- **Seed:** `eval.seed = 42`. Re-running the script gives the same selection.

Result (v1): **122 videos, 32 dev and 90 test, 3.9 hours.** 87 anomaly videos across 13 categories
(Abuse and Fighting have only 5 each under the cap) and 35 Normal. Longest video: 8.7 minutes.

Outputs:

- `eval/videos_v1.json`: video list (path, category, split)
- `data/annotations/uca/{dev,test}_v1.json`: UCA-format annotations of the selected videos
- `data/raw/ucf-crime/{dev,test}/<category>/<video>.mp4`: copies of the videos

## Why

- **~120 videos:** about what one GPU can index in reasonable time. 7 per category weights all 13
  anomaly categories equally, so no single category (e.g. RoadAccidents with 35 videos) dominates.
- **35 Normal (~30% of the set):** measures false alarms. An investigation agent that "finds" a
  crime in Normal footage is wrong, and that can only be measured if Normal footage is in the set.
- **Normal annotations from val, then train:** the alternative was 9 Normal videos (test only) or
  waiting to download Training Normal Videos Part-2. Using val and then train annotations for videos
  already on disk gets to 35 without a new download.
  - Train-annotated videos are kept out of dev, so every dev video uses test/val annotations.
- **Dev split:** used for tuning prompts, window settings and the agent, and as the quick set for
  end-to-end debugging. Test is reported and never tuned on. 8 Normal dev videos keep enough Normal
  footage in dev to tune against false alarms.
- **10-minute cap instead of 5 or none:**
  - *No cap:* 60-minute clips cost a lot of indexing time for very few videos.
  - *5-minute cap:* captions come every ~6 s (8 s windows, 2 s overlap), and plain RAG retrieves a
    top-k of roughly 5–10. On a 1-minute video that is nearly the whole video, so RAG and the agent
    see the same evidence. The agent's tools (`get_timeline`, `track_person`, `zoom_in`) only help
    once evidence is spread beyond top-k. A 5-minute cap would leave only the 3–5 minute videos
    (about 11 annotated events each) as hard cases.
  - *10-minute cap:* also keeps 5–10 minute videos, which have about twice as many annotated events
    (~20). That is where ordering, counting and tracking questions come up naturally and where the
    agent should clearly beat RAG. It still halves total footage (6.8 h → 3.9 h).

## Consequences

- Abuse and Fighting have 5 videos each (1 dev, 4 test); each lost one video over 10 minutes.
- 20 of the 35 Normal videos use **train** annotations. They are only in test.
- No video is longer than 10 minutes, so very long footage is not tested. A small long-video set can
  be added later as a new version once indexing is cheap and stable.
- The size of the agent-vs-RAG gap also depends on the question types: on "what happened?"
  questions RAG keeps up even on long videos. The question generator has to include ordering,
  counting and cross-time questions.
- Changing any setting changes the random draw. A new selection must be written as a new version
  (`videos_v2.json`); the script refuses to overwrite an existing version. Reproduction steps are in
  the README.

## Interview note

The gap between an agent and plain RAG comes from video length, not the model. When a video is
short enough that top-k retrieval returns almost all of it, a plain RAG pipeline already sees
everything, and tools add nothing. The eval set has to include videos long enough that retrieval
alone misses evidence, without letting a few hour-long clips use up the indexing budget.
