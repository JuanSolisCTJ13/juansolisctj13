# Document QA with citation control

[Implementation](service.py) · [Regression cases](../evaluate.py) · [Run the API](../README.md)

The offline route uses cosine similarity over normalized TF-IDF unigrams and bigrams. It returns up to three candidates above a 0.22 score floor. Each candidate must match two terms or one term unique to that passage. The response includes the exact source sentence, identifier and elapsed milliseconds.

**Failure analysis.** The first pass answered “What is the model license?” with a rollback rule because both mentioned a model. The overlap rule rejects this match. It can still accept a misleading rare term or miss a paraphrase. The eight cases were used for tuning, so 8/8 measures regression coverage only. Elapsed time covers local processing, excluding HTTP transport.

## Optional local LLM

With Ollama running on the same host and a model already installed, start the API from the portfolio directory with, for example:

```bash
OLLAMA_MODEL=qwen2.5:7b python -m uvicorn api:app
```

The model selects a source ID or abstains. The server only returns text copied from the retrieved set. An out-of-set ID yields no answer. An unavailable model or malformed JSON returns HTTP 502. Tests simulate the local model. The recorded evaluation uses the extractive default.

This design guards citation membership. A valid citation can still be irrelevant. A larger deployment would need independent relevance labels and a comparison against dense retrieval on paraphrases.
