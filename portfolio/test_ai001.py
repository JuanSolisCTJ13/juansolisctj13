import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from api import app
from rag.benchmark import CASES, CHALLENGE, evaluate
from rag.engine import Engine

client = TestClient(app)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()

    def test_snapshot_changes_on_document_edit(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            row = {"id": "x", "version": "1", "sections": {"one": "First draft"}}
            path.write_text(json.dumps([row]))
            original = Engine(path).version
            row["sections"]["one"] = "Second draft"
            path.write_text(json.dumps([row]))
            self.assertNotEqual(Engine(path).version, original)
            path.write_text(json.dumps([row, row]))
            with self.assertRaises(ValueError):
                Engine(path)

    def test_abstain_without_calling_model(self):
        with patch("rag.engine.httpx.post") as post:
            for question in ["the and", "model license", "What is the training budget?"]:
                self.assertEqual(self.engine.ask(question, "demo")["status"], "abstained")
            post.assert_not_called()

    def test_model_cannot_introduce_unretrieved_text(self):
        with patch("rag.engine.httpx.post") as post:
            for selection in ["ops@1.2#retention", "made-up", None]:
                post.return_value.json.return_value = {"response": json.dumps({"source": selection})}
                result = self.engine.ask("model drift", "demo")
                self.assertIsNone(result["answer"])

    def test_exact_quote(self):
        with patch("rag.engine.httpx.post") as post:
            key = "models@2.1#drift"
            post.return_value.json.return_value = {"response": json.dumps({"source": key})}
            self.assertEqual(self.engine.ask("model drift", "demo")["answer"], self.engine.docs[key])

    def test_development_gate(self):
        report = evaluate(self.engine)
        self.assertEqual(report["invalid_quotes"], 0)
        self.assertEqual(report["false_answers_on_unsupported"], 0)
        self.assertGreaterEqual(report["correct_answers"], 17)

    def test_api_citation(self):
        response = client.post("/v2/ask", json={"question": "inference timeout"}).json()
        corpus = client.get("/v2/corpus").json()
        self.assertEqual(response["snapshot"], corpus["snapshot"])
        self.assertEqual(response["answer"], corpus["passages"][response["citation"]])

    def test_request_validation(self):
        for data in [{"question": " "}, {"question": "a" * 501}, {"question": "x", "dsn": "bad"}]:
            self.assertEqual(client.post("/v2/ask", json=data).status_code, 422)

    def test_unavailable_snapshot(self):
        backend = Mock()
        backend.nearest.side_effect = LookupError()
        with patch("rag.routes.engine.store", backend):
            result = client.post("/v2/ask", json={"question": "inference timeout"})
            self.assertEqual(result.status_code, 503)

    @patch.dict(os.environ, OLLAMA_MODEL="demo")
    @patch("rag.engine.httpx.post")
    def test_bad_model_payload(self, post):
        post.return_value.json.return_value = {"response": "{}"}
        self.assertEqual(client.post("/v2/ask", json={"question": "drift"}).status_code, 502)


@unittest.skipUnless(os.getenv("TEST_PGVECTOR_DSN"), "requires ephemeral PostgreSQL")
class PostgresTests(unittest.TestCase):
    def test_idempotence_and_parity(self):
        from rag.postgres import Postgres
        store = Postgres(os.environ["TEST_PGVECTOR_DSN"])
        local, remote = Engine(), Engine(store=store)
        store.ingest(local)
        store.ingest(local)
        for question, _ in CASES + CHALLENGE:
            with self.subTest(question=question):
                self.assertEqual(local.ask(question)["citation"], remote.ask(question)["citation"])
        with self.assertRaises(LookupError):
            store.nearest("not-ingested", local.vectors[0])
