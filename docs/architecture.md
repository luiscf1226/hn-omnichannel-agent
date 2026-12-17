# Architecture

## Request lifecycle

1. **Ingress.** `POST /webhook` verifies `X-Hub-Signature-256` (HMAC-SHA256 of the raw body with the app secret, constant-time compare) before parsing anything. `channels/meta.py` normalises five payload shapes into one `InboundMessage` and resolves the tenant from the Meta asset id (WhatsApp `phone_number_id`, page id, Instagram account id). Delivery statuses, echoes and the page's own comments are skipped. The endpoint returns 200 immediately; processing runs in a background task. `GET /webhook` answers Meta's `hub.challenge` handshake.
2. **Service.** `AgentService.handle()` de-duplicates on `tenant:message_id` (Meta retries), takes a per-thread lock, and invokes the graph with `thread_id = tenant:channel:user`. If the thread still has a draft waiting for approval, the new message supersedes it.
3. **Graph.** Runs until `END` or until `human_review` calls `interrupt()`. Every node transition is checkpointed.
4. **Review.** `AgentService.decide()` resumes the thread with `Command(resume={"action": "approve" | "edit" | "reject", ...})`.
5. **Egress.** `send` builds `OutboundMessage`s and hands them to the outbound adapter. `DemoOutbound` builds the exact Graph API request and records it in the outbox table; it performs no network I/O.

The simulator calls the same `AgentService.handle()` with a synthetic `InboundMessage`, so the UI and the webhook share everything after normalisation.

## Graph nodes

| Node | Responsibility | Side effects |
|---|---|---|
| `normalize` | lowercase, strip accents, collapse elongations, expand Honduran slang and chat-speak, repair typos phonetically (`sita`→`cita`, `conzulta`→`consulta`); resets per-turn state | none |
| `detect_language` | `es` / `en` / `mixed` from stop-word ratios; picks the reply language | none |
| `injection_guard` | regex families: instruction override, prompt/secret exfiltration, role-play jailbreaks, fake authority, coerced actions, role markup | none |
| `refuse` | fixed refusal; comments get no reply at all | none |
| `classify_intent` | intent + confidence (LLM provider), entities (catalog items with quantities, date, time, party size), tenant-defined sensitive topics, business hours, slot carry-over from the previous turn | none |
| `route` | `knowledge` / `tools` / `smalltalk` / `handoff`, and the delivery mode (`dm`, `comment_public`, `comment_private`) | none |
| `retrieve` | top-k chunks from the tenant's knowledge base (catalog entries down-weighted for non-price questions) | none |
| `run_tools` | plans tool calls (provider), validates args (Pydantic), executes read-only/internal tools, turns a free requested slot into a *proposed* `book_appointment` | may open a ticket |
| `compose` | deterministic draft from tenant tone + retrieved chunk + tool results; optional LLM rewrite; groundedness check | none |
| `policy_gate` | collects escalation reasons | none |
| `notify_hold` | creates the review record, sends the holding message (or the public nudge on comments) | review row, outbound |
| `human_review` | `interrupt()` with the draft, reasons and pending action | none (re-runs on resume) |
| `execute_action` | applies the edit, executes the approved action, handles "slot taken meanwhile" | books the slot |
| `send` | delivers the final reply according to the delivery mode | outbound |
| `finalize` | appends the turn to thread memory, stores booking slots for the next turn | none |

### Escalation reasons (`policy_gate`)

`non_text_message`, `emergency`, `sensitive:<topic>`, `complaint` (or any intent in `always_review_intents`), `booking_action`, `booking_change`, `quote_over_threshold`, `low_confidence`, `no_grounding`, `handoff`. All thresholds and topics come from the tenant YAML.

## State

`AgentState` (`graph/state.py`) is a `TypedDict` of JSON-friendly values so any checkpointer can serialise it.

- **Per-turn** (reset by `normalize`): `normalized`, `language`, `guard`, `intent`, `confidence`, `entities`, `sensitive`, `route`, `delivery`, `retrieved`, `citations`, `tool_calls`, `pending_action`, `draft`, `grounding`, `review_reasons`, `review_id`, `decision`, `final_reply`, `outbound`, `status`, `trace`.
- **Thread memory** (persists): `history` (append-only reducer), `previous_intent`, `booking_ctx` (slots collected so far), `turn_count`.

`now` is part of the input, so tests and evals control the clock (after-hours cases are deterministic).

## Human-in-the-loop and persistence

- `interrupt()` lives in a node with no side effects, because LangGraph re-executes the interrupted node from its first line on resume. The review record and holding message are created in `notify_hold` (before), the booking in `execute_action` (after).
- The checkpoint is the source of truth for a paused draft. `tests/test_graph.py::test_interrupt_survives_a_restart_and_can_be_resumed` closes the service while a draft is pending, opens a new one on the same SQLite files, finds the pending review, approves it, and checks that the appointment is booked and the history is intact.
- Checkpointer choice: `CHECKPOINTER=sqlite` (default, `data/checkpoints.sqlite`), `postgres` (`POSTGRES_URL`, extra `.[postgres]`), or `memory` (evals/tests). The Postgres path was verified manually against a local Postgres 16 (pause → restart → approve); CI does not run it.
- The operational tables (appointments, tickets, outbox, review index, dedupe) are a separate SQLite file standing in for the client's real systems.

## Retrieval and grounding

- Per tenant, one in-memory index over: auto-generated `config:hours` and `config:location`, each FAQ (`faq:<id>`), each catalog item (`catalog:<sku>`), and each `## section` of the markdown knowledge docs (`doc:<file>#<slug>`).
- "Embeddings" are sparse TF-IDF vectors over word stems plus character 4-grams (typo tolerance), with a small EN→ES glossary for English queries. `Embedder` is a protocol: a real embedding model is a drop-in replacement.
- Answers below `MIN_RETRIEVAL_SCORE` are not attempted: the draft says the team will confirm, and the turn escalates with `no_grounding`.
- With a hosted LLM, `compose` asks the model to *rewrite* the grounded draft in the tenant's tone, then compares the numbers (prices, times, quantities) in the rewrite against the draft and cited facts. Any number that cannot be traced discards the rewrite.

## LLM provider seam

`LLMProvider` has three task-level methods: `classify`, `plan_tools`, `compose`.

- `OfflineProvider` (default): lexicon + margin-based confidence, prototype similarity with the local embedder as a fallback, rule-based tool planning, template drafts.
- `JSONChatProvider` → `OpenAIProvider`, `AnthropicProvider`: one `_chat(system, user)` primitive per vendor; outputs are parsed and validated, and any error falls back to the offline answer for that task. The customer message is always passed as data inside a JSON payload, and flagged messages never reach the model at all.

## Threat model (what was considered)

| Threat | Mitigation |
|---|---|
| Forged webhook | HMAC signature on the raw body; production mode refuses to start without real secrets |
| Replayed / retried webhook | idempotency key per `tenant:message_id` |
| Prompt injection via customer text or public comments | guard before any tool/RAG/LLM; fixed refusal; no public reply to attacks |
| Model hallucinating prices or policies | extractive drafts, groundedness check on rewrites, `no_grounding` escalation |
| Model taking actions | tools are schema-validated; the only customer-visible side effect needs human approval and is proposed by code |
| Cross-tenant leakage | one knowledge base and catalog per tenant; thread ids include the tenant |
| Sensitive advice (medical/legal) | tenant-defined topics force a safe draft and human review |
| Double booking | unique `(tenant, start)` constraint; approval re-checks the slot |

Not addressed in this build: reviewer authentication, rate limiting, PII retention, encrypted storage, and adversarial robustness of the regex guard.

## Testing strategy

- **Unit**: tenant validation errors, normalisation/slang/typos, date parsing, quantity extraction, guard true/false positives, retrieval, tools.
- **Graph integration**: every route, approve/edit/reject, superseded drafts, slot races, comment delivery modes, multi-turn slot filling, restart persistence.
- **HTTP**: verification handshake, invalid/tampered signatures, all fixture payloads, idempotent redelivery, simulator + review API.
- **Provider plumbing**: a stub model exercising the hosted-LLM path, including garbage output and an invented price.
- **Evals**: 93 labelled cases with metric floors, run in CI on Python 3.11–3.13.
