"""Run the same labeled queries through both rankers. No network by default."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from rag.engine import Engine

CASES = json.loads(Path(__file__).with_name("cases.json").read_text())


CHALLENGE = json.loads(Path(__file__).with_name("challenge.json").read_text())


def evaluate(engine, hybrid=True, model="", cases=CASES):
    errors = []
    hits = correct = refusals = invalid = 0
    reciprocal = 0.0
    positives = sum(label is not None for _, label in cases)
    for question, label in cases:
        result = engine.ask(question, model=model, hybrid=hybrid)
        actual = result["citation"]
        candidates = [row["source"] for row in result["candidates"]]
        if label is None:
            refusals += actual is None
        else:
            correct += actual == label
            if label in candidates:
                hits += 1
                reciprocal += 1 / (1 + candidates.index(label))
        if actual is not None:
            invalid += actual not in candidates or engine.docs.get(actual) != result["answer"]
        if actual != label:
            errors.append({"question": question, "expected": label, "actual": actual})
    negatives = len(cases) - positives
    return {
        "answerable": positives, "unsupported": negatives,
        "recall_at_3": round(hits / positives, 4),
        "mrr_at_3": round(reciprocal / positives, 4),
        "correct_answers": correct, "correct_refusals": refusals,
        "false_answers_on_unsupported": negatives - refusals,
        "invalid_quotes": invalid, "errors": errors,
    }


def latency(engine, rounds):
    samples = []
    for _ in range(rounds):
        for question, _ in CASES:
            start = perf_counter()
            engine.ask(question)
            samples.append((perf_counter() - start) * 1000)
    return {"samples": len(samples), "milliseconds": {
        f"p{p}": round(float(np.percentile(samples, p)), 3) for p in [50, 95, 99]
    }}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=0)
    parser.add_argument("--ollama", action="store_true")
    args = parser.parse_args()
    engine = Engine()
    report = {"snapshot": engine.version, "bm25": evaluate(engine, False),
              "hybrid": evaluate(engine),
              "challenge_bm25": evaluate(engine, False, cases=CHALLENGE),
              "challenge_hybrid": evaluate(engine, cases=CHALLENGE)}
    if args.ollama:
        report["ollama_selection"] = evaluate(engine, model=os.environ["OLLAMA_MODEL"])
    if args.rounds > 0:
        report["warm_hybrid"] = latency(engine, args.rounds)
    print(json.dumps(report, indent=2))
