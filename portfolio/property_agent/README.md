# Property Agent · constrained tool orchestration

[Implementation](service.py) · [Run the API](../README.md)

A deterministic controller handles structured turns. The caller sends the previous state and a patch. No conversations are stored on the server. A language model could supply patches through the schema in OpenAPI. The current endpoint accepts structured data only.

| Turn | Patch | Decision |
| --- | --- | --- |
| 1 | `{"city":"Calama"}` | Ask for budget before calling search |
| 2 | `{"max_uf":3200}` | Return C1 and C2 in ascending price order |
| 3 | `{"min_beds":3}` | Return C2 |
| 4 | `{"max_uf":3000}` | Return no matches and preserve all constraints |
| 5 | `{"min_beds":null}` | Clear only bedroom preference and return C1 |

Prices use Chilean UF. Omission preserves a constraint, explicit null removes it. The schema rejects unknown fields and invalid budgets. The read-only search tool cannot book a visit or contact a seller. For a real catalog, enforce authorization independently of caller-supplied state.
