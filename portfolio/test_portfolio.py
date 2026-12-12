import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from api import app
from evaluate import retrieval
from rag.service import answer
from ranking.model import NextItem, evaluate, metrics

client = TestClient(app)


class RetrievalTests(unittest.TestCase):
    def test_regression_set(self):
        self.assertEqual(retrieval()["errors_question_expected_actual"], [])

    def test_ambiguous_term(self):
        self.assertIsNone(answer("model license")["answer"])

    def test_reject_blank(self):
        self.assertEqual(client.post("/ask", json={"question": " "}).status_code, 422)

    @patch("rag.service.httpx.post")
    def test_unknown_citation(self, post):
        post.return_value.json.return_value = {"response": '{"source":"ml-03"}'}
        self.assertIsNone(answer("vibration sensors", "demo")["citation"])

    @patch("rag.service.httpx.post")
    def test_model_uses_exact_quote(self, post):
        post.return_value.json.return_value = {"response": '{"source":"ops-02"}'}
        result = answer("vibration sensors", "demo")
        self.assertEqual(result["answer"], result["candidates"][0]["quote"])

    @patch.dict(os.environ, OLLAMA_MODEL="demo")
    @patch("rag.service.httpx.post", side_effect=httpx.ReadTimeout("slow"))
    def test_timeout(self, post):
        self.assertEqual(client.post("/ask", json={"question": "drift"}).status_code, 502)


class PropertyTests(unittest.TestCase):
    def turn(self, patch, state=None):
        response = client.post("/properties", json={"patch": patch, "state": state or {}})
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_dialog(self):
        first = self.turn({"city": "Calama"})
        self.assertEqual(first["missing"], ["max_uf"])
        self.assertFalse(first["tools"])
        second = self.turn({"max_uf": 3200}, first["state"])
        self.assertEqual([x["id"] for x in second["matches"]], ["C1", "C2"])
        third = self.turn({"min_beds": 3}, second["state"])
        self.assertEqual([x["id"] for x in third["matches"]], ["C2"])

    def test_clear(self):
        result = self.turn({"city": None}, {"city": "Calama", "max_uf": 3000})
        self.assertEqual(result["action"], "clarify")

    def test_no_relaxation(self):
        self.assertEqual(self.turn({"city": "Calama", "max_uf": 1})["action"], "no_match")

    def test_invalid_fields(self):
        for bad in [{"admin": True}, {"max_uf": -10}, {"max_uf": True}]:
            self.assertEqual(client.post("/properties", json={"patch": bad}).status_code, 422)


class RankingTests(unittest.TestCase):
    def test_unseen_context(self):
        model = NextItem([[1, 2, 2]])
        self.assertEqual(model.recommend([999]), [2, 1])
        self.assertEqual(model.recommend([]), [2, 1])

    def test_holdout_unseen_target(self):
        model = NextItem([[1, 2]])
        self.assertEqual(metrics(model, [[1, 3]])["Recall@5"], 0)

    def test_baseline(self):
        report = evaluate()
        self.assertGreater(report["markov"]["NDCG@5"], report["popularity"]["NDCG@5"])

    def test_api(self):
        response = client.post("/recommend", json={"items": [1, 2], "k": 3})
        self.assertEqual(len(set(response.json()["items"])), 3)
        self.assertEqual(client.post("/recommend", json={"items": [], "k": 0}).status_code, 422)
