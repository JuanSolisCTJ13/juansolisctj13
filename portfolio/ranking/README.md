# Next-item recommendations

[Model and generator](model.py) · [Results](../results.json) · [Run the API](../README.md)

The generator creates 1,200 ordered sessions of five views across 30 items (seed 42). Each step follows a local transition with probability 0.7, otherwise it samples a random item. Fit on the first 1,000 sessions. For each remaining session, hide the last view and use the prefix to predict it. Repeated views count as valid targets.

| Method | Recall@5 | NDCG@5 |
| --- | ---: | ---: |
| Global view count | 0.1450 | 0.0899 |
| First-order Markov | 0.7650 | 0.6630 |

A hit contributes one to recall and 1/log2(rank + 1) to discounted gain. One target per session makes ideal gain one. The model ranks outgoing transition counts, breaking ties by training popularity and then item ID. An unseen context falls back to popularity.

The simulator deliberately contains first-order structure. This experiment checks whether the implementation can recover that signal. It cannot estimate conversion lift. A production evaluation would add real timestamps, catalog availability, new-item coverage and an online controlled experiment.
