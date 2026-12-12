import json
from rag.service import answer
from ranking.model import evaluate

CASES = [
    ("When do we calibrate vibration sensors?", "ops-02"),
    ("Who receives missing telemetry alerts?", "ops-03"),
    ("How long should we archive sensor readings?", "ops-01"),
    ("What triggers a roll back?", "ml-01"),
    ("When is model drift reviewed?", "ml-02"),
    ("What metadata goes with a training run?", "ml-03"),
    ("What is the travel budget?", None),
    ("What is the model license?", None),
]


def retrieval():
    results = [(q, expected, answer(q)["citation"]) for q, expected in CASES]
    errors = [row for row in results if row[1] != row[2]]
    return {"cases": len(results), "correct": len(results) - len(errors),
            "errors_question_expected_actual": errors}


if __name__ == "__main__":
    print(json.dumps({"retrieval": retrieval(), "ranking": evaluate()}, indent=2))
