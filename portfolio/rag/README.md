# AI-001 · Evidence-grounded document QA

A support engineer asks **“What is the inference timeout?”** The API returns **“Set the inference timeout to 30 seconds.”** with citation `platform@3.0#timeout`. Ask about inference pricing and it abstains. All 18 passages are fictional. This is a local prototype for evaluating retrieval and evidence selection.

[API](routes.py) · [Retrieval](engine.py) · [PostgreSQL](postgres.py) · [Evaluation](benchmark.py) · [Recorded errors](report.json) · [Tests](../test_ai001.py)

## Reproduce in five minutes

From the repository root on macOS or Linux:

```bash
cd portfolio
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m rag.benchmark --rounds 40
python -m uvicorn api:app --port 8000
```

In another terminal:

```bash
curl -s localhost:8000/v2/ask -H 'Content-Type: application/json' -d '{"question":"What is the inference timeout?"}'
curl -s localhost:8000/v2/ask -H 'Content-Type: application/json' -d '{"question":"How much does inference cost?"}'
curl -s localhost:8000/v2/corpus
```

The response includes the snapshot hash, selected quote, citation, candidate list, backend, mode and processing time. Verify the quote against the same snapshot from the corpus endpoint. The original [v1 service](service.py) stays available at /ask.

## How evidence flows

1. Load [the handbook](handbook.json). Each section is a passage with a document ID, version and section name. The snapshot hash covers corpus bytes and an encoder identifier.
2. Retrieve up to six BM25 results and six cosine neighbors from 512-dimensional hashed character n-grams. These are lexical features, with no pretrained semantic model. The local path uses NumPy. PostgreSQL uses exact pgvector cosine distance.
3. Merge rankings by reciprocal rank fusion (k = 60). Re-rank using 40% scaled fusion score, 40% query-term coverage and 20% saturated BM25. Retain three candidates with lexical overlap.
4. Require at least 70% normalized query-term coverage. Return the best eligible passage or ask a local LLM to select one. The application supplies the exact source text and rejects unknown IDs.
5. Return an explicit abstention if the evidence fails the gate. Model transport or parsing failures return HTTP 502. A missing index or database failure returns HTTP 503.

## Evaluation and trade-offs

Both rankers use the same coverage gate. Each query has one expected passage or a null label. Recall@3 and MRR@3 measure retrieval before the gate. Correct answers require the expected citation. A quote mismatch checks provenance only. An irrelevant verbatim quote can still mislead.

| Dataset | Ranker | Recall@3 | MRR@3 | Correct answers | Correct abstentions | Invalid quotes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Development](cases.json) | BM25 | 1.00 | 1.00 | 18/18 | 10/10 | 0 |
| Development | Hybrid | 1.00 | 1.00 | 18/18 | 10/10 | 0 |
| [Challenge](challenge.json) | BM25 | 1.00 | 1.00 | 2/6 | 6/6 | 0 |
| Challenge | Hybrid | 1.00 | 1.00 | 2/6 | 6/6 | 0 |

**Decision.** BM25 is the simpler choice for this corpus. Hybrid retrieval remains available in v2 to demonstrate the comparison and storage interface. No retrieval improvement was measured. The development set informed the gate. The small hand-written challenge set exposes four false refusals, including “How often do we check model drift?” where “check” and “review” differ. The next experiment should compare semantic evidence scoring with the lexical gate on newly labeled queries, tracking unsupported answers separately from false refusals.

**Timing.** One warm Python 3.12 run on the development set (40 passes, 1,120 sequential calls) measured p50 0.191 ms, p95 0.311 ms and p99 0.396 ms. This covers the in-memory hybrid engine only. HTTP, PostgreSQL, model calls, concurrency and cold starts are excluded. Timings vary by hardware and are excluded from the deterministic CI comparison.

## Run with PostgreSQL

Use a disposable local database. The following commands use the host Python environment from above. Choose a fresh container name if the example name is taken.

```bash
export POSTGRES_PASSWORD="$(python -c 'import secrets; print(secrets.token_hex(20))')"
docker run -d --rm --name ai001-db -p 127.0.0.1:55432:5432 -e POSTGRES_PASSWORD pgvector/pgvector:pg16
until docker exec ai001-db pg_isready -U postgres; do sleep 1; done
export AI001_DSN="postgresql://postgres:${POSTGRES_PASSWORD}@127.0.0.1:55432/postgres"
python -m rag.postgres
TEST_PGVECTOR_DSN="$AI001_DSN" python -m unittest -v test_ai001.PostgresTests
python -m uvicorn api:app --port 8000
```

Stop the server before switching modes. Clean up with `docker stop ai001-db` and `unset AI001_DSN POSTGRES_PASSWORD`. Re-run ingestion after editing the handbook and restart the service. The importer upserts a version in one transaction. Previous snapshots remain in the table. Only the vectors are remote. BM25 and quoted text stay in memory.

## Optional local LLM

With Ollama available on the same host and the named model already installed:

```bash
export OLLAMA_MODEL=qwen2.5:7b
python -m rag.benchmark --ollama
python -m uvicorn api:app --port 8000
```

The model produces a structured source selection. It cannot write free-form answers. Unit tests mock this boundary. The recorded report uses offline extraction and makes no claim about live LLM hallucination rates.

## Deployment boundary

For an isolated in-memory container run `docker build -t ai001 .` from portfolio, then `docker run --rm -p 127.0.0.1:8000:8000 ai001`. The Dockerfile uses an unprivileged runtime user. CI builds the image, runs the tests and checks PostgreSQL parity separately.

Keep the demo local. The corpus endpoint exposes every passage. Real documents require authentication, authorization before retrieval, a read-only runtime database role, bounded connection pooling and a retention policy. No external service or cloud deployment is required.
