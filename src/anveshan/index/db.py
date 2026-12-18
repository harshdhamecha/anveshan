"""Postgres connection, schema and approximate indexes for the event index (decision 0011).

Plain SQL through psycopg 3; vectors travel as numpy arrays via the pgvector adapter.
"""

from __future__ import annotations

import re
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from anveshan.config import EmbeddingModelSettings, Settings

SCHEMA = Path(__file__).with_name("schema.sql")


class DatabaseUnavailable(RuntimeError):
    pass


def connect(s: Settings, *, test: bool = False) -> psycopg.Connection:
    """Connection to index.database (or its test database), with the schema applied and vectors registered.
    The password comes from POSTGRES_PASSWORD in .env and is never logged.

    Autocommit: every atomic unit is an explicit `with conn.transaction():` block, so an implicit
    transaction left open by a stray query can never turn a build's transaction into a savepoint."""
    db = s.index.database
    if s.postgres_password is None:
        raise DatabaseUnavailable("POSTGRES_PASSWORD is not set in .env")
    try:
        conn = psycopg.connect(host=db.host, port=db.port, dbname=db.test_name if test else db.name,
                               user=db.user, password=s.postgres_password.get_secret_value(),
                               autocommit=True, connect_timeout=3)
    except psycopg.OperationalError as e:
        # The message can echo connection details but never the password.
        raise DatabaseUnavailable(f"cannot reach Postgres at {db.host}:{db.port} "
                                  f"(start it with `docker compose up -d`): {str(e).splitlines()[0]}") from None
    init_schema(conn)
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection) -> None:
    with conn.transaction():
        conn.execute(SCHEMA.read_text())


def register_model(conn: psycopg.Connection, model_id: str, m: EmbeddingModelSettings) -> None:
    """Insert the model row, or check that a stored one has the same name and size."""
    row = conn.execute("SELECT name, dim FROM embedding_models WHERE model_id = %s", (model_id,)).fetchone()
    if row is None:
        conn.execute("INSERT INTO embedding_models (model_id, name, dim) VALUES (%s, %s, %s)",
                     (model_id, m.name, m.dim))
    elif row != (m.name, m.dim):
        raise ValueError(f"model {model_id!r} is stored as {row}, config says {(m.name, m.dim)}: "
                         "use a new model id for a different model")


def _slug(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_id.lower()).strip("_")


def ann_index_name(model_id: str, method: str) -> str:
    return f"event_emb_{method}_{_slug(model_id)}"


def vector_expr(dim: int, column: str = "embedding") -> str:
    """The typed expression every vector query orders by. ANN indexes are built on exactly this
    expression, so a query can use one only if it says the same size."""
    return f"({column}::vector({int(dim)}))"


# One distance operator per ANN method, so a query can reach only its own method's index: with both on
# the same operator Postgres picks whichever it costs lower (an `hnsw` query used the IVF index), and no
# setting switches off one index type. Vectors are length 1, so inner product ranks exactly like cosine.
METHOD_OPCLASS = {"hnsw": "vector_cosine_ops", "ivf": "vector_ip_ops"}
METHOD_OPERATOR = {"flat": "<=>", "hnsw": "<=>", "ivf": "<#>"}


def create_ann_indexes(conn: psycopg.Connection, s: Settings, model_id: str) -> None:
    """(Re)build the IVF and HNSW indexes of one model. Each is a *partial* index (WHERE model_id = ...),
    so Postgres can only use it for a query that filters on that model. Rebuilt on every build: IVF's
    clusters are fitted to the rows present when it is created."""
    m, sc = s.index.models[model_id], s.index.search
    expr, lit = vector_expr(m.dim), model_id.replace("'", "''")
    for method, using, opts in (
            ("ivf", "ivfflat", f"lists = {int(sc.ivf.lists)}"),
            ("hnsw", "hnsw", f"m = {int(sc.hnsw.m)}, ef_construction = {int(sc.hnsw.ef_construction)}")):
        name = ann_index_name(model_id, method)
        conn.execute(f"DROP INDEX IF EXISTS {name}")
        conn.execute(f"CREATE INDEX {name} ON event_embeddings USING {using} ({expr} {METHOD_OPCLASS[method]}) "
                     f"WITH ({opts}) WHERE model_id = '{lit}'")


def versions(conn: psycopg.Connection) -> dict:
    return {"postgres": conn.execute("SHOW server_version").fetchone()[0],
            "pgvector": conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]}
