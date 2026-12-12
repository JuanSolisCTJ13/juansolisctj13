"""Session-based next item ranking with a chronological holdout."""
from collections import Counter, defaultdict
from math import log2
from random import Random
from statistics import mean


def sessions(seed=42, count=1200):
    rng = Random(seed)
    for _ in range(count):
        item = rng.randrange(30)
        path = [item]
        for _ in range(4):
            if rng.random() < 0.7:
                item = (item + rng.choice([1, 1, 2])) % 30
            else:
                item = rng.randrange(30)
            path.append(item)
        yield path


class NextItem:
    def __init__(self, train):
        self.popularity = Counter()
        self.transitions = defaultdict(Counter)
        for session in train:
            self.popularity.update(session)
            for a, b in zip(session, session[1:]):
                self.transitions[a][b] += 1

    def recommend(self, prefix, k=5, baseline=False):
        counts = self.transitions.get(prefix[-1], {}) if prefix and not baseline else {}
        # Repeated views are valid. Popularity breaks ties and handles cold starts.
        return sorted(self.popularity, key=lambda i: (
            -counts.get(i, 0), -self.popularity[i], i
        ))[:k]


def metrics(model, test, baseline=False, k=5):
    recalls, gains = [], []
    for session in test:
        predictions = model.recommend(session[:-1], k, baseline)
        target = session[-1]
        hit = target in predictions
        recalls.append(int(hit))
        gains.append(1 / log2(2 + predictions.index(target)) if hit else 0)
    return {f"Recall@{k}": round(mean(recalls), 4), f"NDCG@{k}": round(mean(gains), 4)}


def evaluate():
    data = list(sessions())
    model = NextItem(data[:1000])
    return {label: metrics(model, data[1000:], baseline)
            for label, baseline in [("popularity", True), ("markov", False)]}
