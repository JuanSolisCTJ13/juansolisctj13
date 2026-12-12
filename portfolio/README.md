# Applied AI engineering · Juan Solís

Three runnable projects share a FastAPI service. Start with the examples below, inspect the tests, then change the fixtures and measure what breaks. All documents, listings and events are synthetic. These experiments are independent of client work and business KPIs.

| Project | Decision under test | Evidence |
| --- | --- | --- |
| [AI-001 · Document QA](rag/) | When should retrieval abstain? | 40 labeled queries comparing BM25 and hybrid retrieval |
| [Property Agent](property_agent/) | Which constraints survive a follow-up? | Multi-turn search, explicit reset and no-match tests |
| [Session ranking](ranking/) | Does recent context beat popularity? | Recall@5 of 0.765 vs 0.145 over 200 held-out sessions |

## Run locally

From the repository root with Python 3.12 on macOS or Linux:

```bash
cd portfolio
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python evaluate.py
python -m uvicorn api:app --port 8000
```

Open [interactive API docs](http://127.0.0.1:8000/docs). No API keys or model downloads are required for default inference. For a container, run these commands inside this directory instead:

```bash
docker build -t applied-ai .
docker run --rm -p 127.0.0.1:8000:8000 applied-ai
```

## Try all three

```bash
curl -s localhost:8000/v2/ask -H 'Content-Type: application/json' -d '{"question":"Who receives missing telemetry alerts?"}'
curl -s localhost:8000/properties -H 'Content-Type: application/json' -d '{"state":{"city":"Calama","max_uf":3200},"patch":{"min_beds":3}}'
curl -s localhost:8000/recommend -H 'Content-Type: application/json' -d '{"items":[2,3,4],"k":5}'
```

Expect citation `ops@1.2#telemetry`, listing `C2`, and five ranked item IDs. Read the [evaluation](evaluate.py), [recorded results](results.json) and [tests](test_portfolio.py). The service uses in-memory fixtures and has no authentication. Keep it local.
