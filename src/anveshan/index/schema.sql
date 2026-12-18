-- Stage 4 event index (decision 0011). Idempotent: run on every connect by anveshan.index.db.init_schema.
-- Approximate (IVF / HNSW) indexes are not here: they are partial per-model indexes created by the build
-- (anveshan.index.db.create_ann_indexes), because each one is tied to one embedding model.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS videos (
    video_id    text PRIMARY KEY,
    split       text NOT NULL,
    category    text NOT NULL,
    duration_s  double precision NOT NULL
);

-- Stage 1 ByteTrack tracks (one row per track, whole video).
CREATE TABLE IF NOT EXISTS tracks (
    video_id    text NOT NULL REFERENCES videos ON DELETE CASCADE,
    track_id    integer NOT NULL,
    class_name  text NOT NULL,
    first_t     double precision NOT NULL,
    last_t      double precision NOT NULL,
    n_frames    integer NOT NULL,
    mean_conf   real NOT NULL,
    PRIMARY KEY (video_id, track_id)
);

-- One row per captioned window of one caption set (tag + grid), including failed and zero-event ones.
CREATE TABLE IF NOT EXISTS windows (
    caption_tag text NOT NULL,
    grid        text NOT NULL,
    video_id    text NOT NULL REFERENCES videos ON DELETE CASCADE,
    window_idx  integer NOT NULL,
    start_s     double precision NOT NULL,
    end_s       double precision NOT NULL,
    status      text NOT NULL,
    scene       text,
    gate_kept   boolean NOT NULL,
    gate_name   text NOT NULL,
    PRIMARY KEY (caption_tag, grid, video_id, window_idx)
);

-- One row per raw caption event. Time = the whole window (phase only orders events inside it).
-- gate_kept is copied from the window so every search filter sits on this table.
CREATE TABLE IF NOT EXISTS events (
    event_key    text PRIMARY KEY,              -- tag|grid|video|window|event
    caption_tag  text NOT NULL,
    grid         text NOT NULL,
    video_id     text NOT NULL,
    window_idx   integer NOT NULL,
    event_idx    integer NOT NULL,
    start_s      double precision NOT NULL,
    end_s        double precision NOT NULL,
    phase        text NOT NULL,
    who          text NOT NULL,
    action       text NOT NULL,
    objects      text[] NOT NULL,
    place        text NOT NULL,                 -- the caption's `where` (a reserved word in SQL)
    anomaly      boolean NOT NULL,
    is_duplicate boolean NOT NULL,              -- stored, never used to drop rows
    gate_kept    boolean NOT NULL,
    text         text NOT NULL,                 -- index.text_template, the embedded text
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    UNIQUE (caption_tag, grid, video_id, window_idx, event_idx),
    FOREIGN KEY (caption_tag, grid, video_id, window_idx) REFERENCES windows ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS events_scope ON events (caption_tag, grid, video_id);
CREATE INDEX IF NOT EXISTS events_tsv ON events USING gin (tsv);

CREATE TABLE IF NOT EXISTS embedding_models (
    model_id  text PRIMARY KEY,                 -- index.models key, e.g. bge-large
    name      text NOT NULL,
    dim       integer NOT NULL CHECK (dim > 0),
    UNIQUE (model_id, dim)
);

-- One vector per (event, model). The column has no fixed size so models of any size fit; the CHECK
-- ties each vector's length to its row's dim, and the FK ties (model_id, dim) to the model table.
CREATE TABLE IF NOT EXISTS event_embeddings (
    event_key  text NOT NULL REFERENCES events ON DELETE CASCADE,
    model_id   text NOT NULL,
    dim        integer NOT NULL,
    embedding  vector NOT NULL CHECK (vector_dims(embedding) = dim),
    PRIMARY KEY (event_key, model_id),
    FOREIGN KEY (model_id, dim) REFERENCES embedding_models (model_id, dim)
);

-- Repeats of one event across overlapping windows share a group_id (decision 0013). Computed per
-- embedding model and per window set: `gated` (kept windows only, as production) and `all`.
CREATE TABLE IF NOT EXISTS event_groups (
    event_key   text NOT NULL REFERENCES events ON DELETE CASCADE,
    model_id    text NOT NULL REFERENCES embedding_models,
    window_set  text NOT NULL CHECK (window_set IN ('gated', 'all')),
    group_id    text NOT NULL,                  -- event_key of the chain's first event
    PRIMARY KEY (event_key, model_id, window_set)
);

-- Embedding cache: rebuilding with unchanged text calls no model.
CREATE TABLE IF NOT EXISTS embedding_cache (
    model_id     text NOT NULL,
    kind         text NOT NULL CHECK (kind IN ('doc', 'query')),
    text_sha256  text NOT NULL,
    embedding    vector NOT NULL,
    PRIMARY KEY (model_id, kind, text_sha256)
);

-- Reranker score cache (anveshan.index.rerank): one score per (model, hash of the exact two texts sent).
CREATE TABLE IF NOT EXISTS rerank_cache (
    model_id      text NOT NULL,
    input_sha256  text NOT NULL,
    score         double precision NOT NULL,
    PRIMARY KEY (model_id, input_sha256)
);
