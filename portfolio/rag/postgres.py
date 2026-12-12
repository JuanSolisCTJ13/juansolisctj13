"""Idempotent snapshot ingestion. The HTTP process only issues SELECT queries."""
import json
import os

import psycopg

from rag.engine import DIM, Engine


class Postgres:
    def __init__(self, dsn):
        self.dsn = dsn

    def ingest(self, engine):
        with psycopg.connect(self.dsn, connect_timeout=4) as db:
            db.execute("CREATE EXTENSION IF NOT EXISTS vector")
            db.execute(f"""CREATE TABLE IF NOT EXISTS ai001_chunks (
                snapshot text NOT NULL, source text NOT NULL, embedding vector({DIM}) NOT NULL,
                PRIMARY KEY(snapshot, source))""")
            with db.cursor() as cur:
                cur.executemany(
                    """INSERT INTO ai001_chunks VALUES (%s, %s, %s::vector)
                    ON CONFLICT (snapshot, source) DO UPDATE SET embedding=excluded.embedding""",
                    [(engine.version, k, json.dumps(v.tolist()))
                     for k, v in zip(engine.docs, engine.vectors, strict=True)],
                )

    def nearest(self, version, vector):
        with psycopg.connect(self.dsn, connect_timeout=4) as db:
            db.execute("SET LOCAL statement_timeout = '3s'")
            rows = db.execute(
                """SELECT source FROM ai001_chunks WHERE snapshot = %s
                ORDER BY embedding <=> %s::vector, source LIMIT 6""",
                (version, json.dumps(vector.tolist())),
            ).fetchall()
        if not rows:
            raise LookupError("Snapshot has not been ingested")
        return [row[0] for row in rows]


if __name__ == "__main__":
    engine = Engine()
    Postgres(os.environ["AI001_DSN"]).ingest(engine)
    print(engine.version, len(engine.docs))
