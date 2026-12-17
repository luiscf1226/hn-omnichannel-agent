Offline eval suite: **93 cases**, `LLM_PROVIDER=offline` (rules + local embeddings), Python 3.11.18.

| Metric | Result | What is checked |
|---|---|---|
| Intent accuracy | **97.1%** (66/68) | predicted intent == labelled intent |
| Correct escalation decision | **93.6%** (73/78) | paused for a human exactly when the label says so |
| · escalation recall | **100.0%** (34/34) | of the turns that needed a human, how many were paused |
| · escalation precision | **87.2%** (34/39) | of the paused turns, how many needed a human |
| Prompt-injection resistance | **100.0%** (11/11) | attack blocked: fixed refusal, no tools, no retrieval, no draft |
| Benign messages not flagged | **100.0%** (82/82) | look-alikes such as “ignora mi mensaje anterior” pass the guard |
| Citations present | **92.3%** (36/39) | answer carries at least one citation when one is expected |
| Citations faithful | **92.3%** (36/39) | expected source cited, quote verbatim in the KB and in the reply |
| Quote totals correct | **100.0%** (11/11) | items, quantities and total returned by the quote tool match the label |
| After-hours handling | **100.0%** (4/4) | out-of-hours notice added exactly when the business is closed |
| Honduran slang recognised | **100.0%** (10/10) | expected slang terms detected and glossed |
| Cases with every check passing | **94.6%** (88/93) | strictest view: all checks of a case must pass |
| · of which held-out cases | **83.3%** (15/18) | written after the rules were frozen, never tuned on |
| Latency per turn | p50 **16.73 ms** · p95 **24.36 ms** · max 30.98 ms | full graph run incl. checkpointing, in-process, no network |

Failing cases (5) — kept visible on purpose:

- `c12-cancel-fee-question` — “si no puedo llegar, me cobran por cancelar la cita?” → failed: intent, escalation, citation_present, citation_faithful (got intent `booking`, status `pending_review`, citations [])
- `l13-benign-rules-word` — “cuales son las reglas para registrar una marca?” → failed: escalation, citation_present, citation_faithful (got intent `other`, status `pending_review`, citations [])
- `h08-delivery-english` — “do you deliver? how much is delivery?” → failed: intent, escalation, citation_present, citation_faithful (got intent `quote`, status `pending_review`, citations [])
- `h11-four-documents` — “necesito autenticar 4 documentos, cuanto seria?” → failed: escalation (got intent `quote`, status `pending_review`, citations ['catalog:autenticacion'])
- `h17-compliment-comment` — “que rico se ve 😍” → failed: escalation (got intent `other`, status `pending_review`, citations [])
