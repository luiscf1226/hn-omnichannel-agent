"""The LangGraph state machine.

normalize → detect_language → injection_guard ─┬─(flagged)→ refuse ───────────────────────────┐
                                               └→ classify_intent → route ─┬→ retrieve ──┐      │
                                                                           ├→ run_tools ─┤      │
                                                                           └─────────────┴→ compose → policy_gate
policy_gate ─┬─(needs human)→ notify_hold → human_review [interrupt()] ─┬─(approve/edit)→ execute_action → send → finalize
             ├─(auto, with action)→ execute_action                      └─(reject)→ finalize
             └─(auto)→ send
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from ..channels.outbound import OutboundAdapter
from ..compose import ComposeContext, Phraser, fmt_opening, render_draft, ungrounded_numbers
from ..guard import check_injection
from ..llm import ClassifyRequest, ComposeRequest, LLMProvider, PlanRequest
from ..models import Channel, InboundMessage, Intent, OutboundMessage, ToolCall
from ..nlu import detect_sensitive, extract_datetime, extract_items, extract_party_size, is_booking_change
from ..rag import Hit, KnowledgeBase
from ..store import AppStore
from ..tenants import TenantRegistry
from ..text import Normalized, detect_language, normalize, tokenize
from ..tools import ToolContext, execute_tool, slot_start
from .state import PER_TURN_DEFAULTS, AgentState

_HUMAN = re.compile(
    r"gerente|encargad|duen|supervisor|humano|persona|alguien|asesor|manager|human|person|agent"
)


@dataclass
class Deps:
    registry: TenantRegistry
    kbs: dict[str, KnowledgeBase]
    store: AppStore
    llm: LLMProvider
    outbound: OutboundAdapter


def build_graph(deps: Deps, checkpointer=None):
    def tenant_of(state: AgentState):
        return deps.registry.get(state["tenant_id"])

    def inbound_of(state: AgentState) -> InboundMessage:
        return InboundMessage(**state["inbound"])

    def now_of(state: AgentState) -> datetime:
        return datetime.fromisoformat(state["now"])

    def trace(state: AgentState, note: str) -> list[str]:
        return [*state.get("trace", []), note]

    def tool_ctx(state: AgentState) -> ToolContext:
        tenant = tenant_of(state)
        return ToolContext(tenant, deps.kbs[tenant.id], deps.store, inbound_of(state), now_of(state))

    def phraser(state: AgentState) -> Phraser:
        return Phraser(tenant_of(state), state["language"].get("reply_language", "es"))

    def when_phrase(state: AgentState) -> str:
        t, tenant, now = phraser(state), tenant_of(state), now_of(state)
        if state["within_hours"]:
            return t("soon")
        return t("when_open", next_opening=fmt_opening(tenant.next_opening(now), now, t.lang))

    def deliver(state: AgentState, msg: OutboundMessage) -> dict:
        deps.outbound.send(msg, tenant_of(state), inbound_of(state).thread_id)
        return msg.model_dump(mode="json")

    # ------------------------------------------------------------------ nodes
    def normalize_node(state: AgentState) -> dict:
        tenant, inbound = tenant_of(state), inbound_of(state)
        vocab = sorted(
            {
                tok
                for item in tenant.catalog
                for phrase in [item.name, *item.aliases]
                for tok in tokenize(phrase.lower())
                if len(tok) >= 4
            }
        )
        norm = normalize(inbound.text, extra_vocab=vocab)
        note = f"normalize: canon='{norm.canon}'" + (f" repairs={norm.repairs}" if norm.repairs else "")
        return {**PER_TURN_DEFAULTS, "normalized": norm.__dict__, "trace": [note]}

    def detect_language_node(state: AgentState) -> dict:
        norm = Normalized(**state["normalized"])
        language = detect_language(norm)
        slang = ", ".join(s["term"] for s in norm.slang) or "-"
        return {
            "language": language,
            "trace": trace(state, f"detect_language: {language['language']} slang=[{slang}]"),
        }

    def injection_guard_node(state: AgentState) -> dict:
        guard = check_injection(inbound_of(state).text)
        return {
            "guard": guard,
            "trace": trace(state, f"injection_guard: flagged={guard['flagged']} {guard['categories']}"),
        }

    def refuse_node(state: AgentState) -> dict:
        text = phraser(state)("injection")
        delivery = "none" if inbound_of(state).channel.is_comment else "dm"  # never engage publicly
        return {
            "draft": text,
            "final_reply": text,
            "status": "blocked",
            "route": "refuse",
            "delivery": delivery,
            "trace": trace(state, "refuse: fixed refusal, no retrieval / tools / LLM"),
        }

    def classify_intent_node(state: AgentState) -> dict:
        tenant, inbound, now = tenant_of(state), inbound_of(state), now_of(state)
        norm = Normalized(**state["normalized"])
        when = extract_datetime(norm.light, now.astimezone(tenant.tz))
        entities: dict = {
            "items": extract_items(norm.tokens, tenant),
            "date": when["date"],
            "time": when["time"],
            "party_size": extract_party_size(norm.light),
        }
        sensitive = detect_sensitive(norm.tokens, tenant)
        previous = state.get("previous_intent")
        ctx_slots = state.get("booking_ctx") or {}
        has_slots = bool(entities["date"] or entities["time"])
        if inbound.message_type != "text":
            result_intent, confidence, detail = (
                Intent.OTHER,
                0.3,
                {"signals": ["non-text message"], "source": "rules"},
            )
        else:
            result = deps.llm.classify(
                ClassifyRequest(
                    inbound.text,
                    norm.canon,
                    tenant,
                    previous,
                    has_slots or bool(ctx_slots),
                    state.get("history", [])[-6:],
                )
            )
            result_intent, confidence = result.intent, result.confidence
            detail = {"scores": result.scores, "signals": result.signals, "source": result.source}
        if result_intent == Intent.BOOKING:
            for key in ("date", "time", "service_sku", "party_size"):  # slot filling across turns
                entities[key] = entities.get(key) or ctx_slots.get(key)
            bookable = [i["sku"] for i in entities["items"] if tenant.item(i["sku"]).bookable]
            if bookable:
                entities["service_sku"] = bookable[0]
            entities["booking_change"] = is_booking_change(norm.canon)
        entities["emergency"] = sensitive["emergency"]
        entities["human_requested"] = any(
            s.startswith("complaint:") and _HUMAN.search(s) for s in detail.get("signals", [])
        )
        smalltalk = next(
            (s.split(":", 1)[1] for s in detail.get("signals", []) if s.startswith("smalltalk:")), None
        )
        return {
            "intent": result_intent.value,
            "confidence": confidence,
            "intent_detail": detail,
            "entities": entities,
            "sensitive": sensitive,
            "smalltalk": smalltalk,
            "within_hours": tenant.is_open(now),
            "trace": trace(
                state, f"classify_intent: {result_intent.value} ({confidence:.2f}) via {detail['source']}"
            ),
        }

    def route_node(state: AgentState) -> dict:
        inbound, intent = inbound_of(state), state["intent"]
        if (
            state["sensitive"].get("topics")
            or state["sensitive"].get("emergency")
            or inbound.message_type != "text"
        ):
            route = "handoff"
        elif intent in (Intent.QUOTE, Intent.BOOKING, Intent.COMPLAINT):
            route = "tools"
        elif state.get("smalltalk"):
            route = "smalltalk"
        else:
            route = "knowledge"
        if not inbound.channel.is_comment:
            delivery = "dm"
        else:  # public comments: only generic info is answered in public, the rest moves to a private reply
            delivery = "comment_public" if route in ("knowledge", "smalltalk") else "comment_private"
        return {
            "route": route,
            "delivery": delivery,
            "trace": trace(state, f"route: {route} / {delivery} (channel={inbound.channel.value})"),
        }

    def retrieve_node(state: AgentState) -> dict:
        kb = deps.kbs[state["tenant_id"]]
        hits = kb.search(state["normalized"]["canon"], k=3, catalog_weight=0.5)
        retrieved = [{"source_id": h.chunk.source_id, "title": h.chunk.title, "score": h.score} for h in hits]
        top = f"{retrieved[0]['source_id']} ({retrieved[0]['score']:.2f})" if retrieved else "nothing"
        return {"retrieved": retrieved, "trace": trace(state, f"retrieve: top={top}")}

    def run_tools_node(state: AgentState) -> dict:
        tenant = tenant_of(state)
        ctx = tool_ctx(state)
        plan = deps.llm.plan_tools(
            PlanRequest(
                ctx.inbound.text,
                state["normalized"]["canon"],
                state["intent"],
                state["entities"],
                tenant,
                state["now"],
            )
        )
        calls: list[ToolCall] = []
        pending = None
        for call in plan:
            if (
                call.name == "book_appointment"
            ):  # side effects are proposed by code, never executed from a plan
                continue
            done = execute_tool(ctx, call)
            calls.append(done)
            result = done.result or {}
            if (
                done.name == "check_availability"
                and result.get("requested_available")
                and not state["entities"].get("booking_change")
            ):
                start = slot_start(tenant, result["date"], result["requested_time"])
                party = state["entities"].get("party_size")
                args = {
                    "service_sku": result["service"]["sku"],
                    "start": start.isoformat(),
                    "notes": f"party_size={party}" if party else "",
                }
                pending = {"tool": "book_appointment", "args": args}
                calls.append(ToolCall(name="book_appointment", args=args, status="proposed"))
        names = ", ".join(f"{c.name}[{c.status}]" for c in calls) or "none"
        return {
            "tool_calls": [c.model_dump(mode="json") for c in calls],
            "pending_action": pending,
            "trace": trace(state, f"run_tools: {names}"),
        }

    def compose_node(state: AgentState) -> dict:
        tenant, inbound = tenant_of(state), inbound_of(state)
        kb = deps.kbs[tenant.id]
        lang = state["language"].get("reply_language", "es")
        threshold = tenant.escalation.low_confidence_threshold
        ctx = ComposeContext(
            tenant=tenant,
            lang=lang,
            intent=Intent(state["intent"]),
            now=now_of(state),
            within_hours=state["within_hours"],
            first_turn=state.get("turn_count", 0) == 0,
            low_confidence=state["confidence"] < threshold,
            smalltalk=state.get("smalltalk"),
            hits=[Hit(kb.by_id[r["source_id"]], r["score"]) for r in state.get("retrieved", [])],
            tool_calls=[ToolCall(**c) for c in state.get("tool_calls", [])],
            pending_action=state.get("pending_action"),
            sensitive=state.get("sensitive", {}),
            booking_change=bool(state["entities"].get("booking_change")),
            human_requested=bool(state["entities"].get("human_requested")),
            non_text=inbound.message_type != "text",
        )
        draft = render_draft(ctx, kb)
        facts = [c.quote for c in draft.citations] + [str(c.result) for c in ctx.tool_calls if c.result]
        text = deps.llm.compose(
            ComposeRequest(inbound.text, lang, tenant, draft.text, facts, state.get("history", [])[-6:])
        )
        grounding = {
            "provider": deps.llm.name,
            "rewritten": text != draft.text,
            "fallback_to_template": False,
            "ungrounded": [],
        }
        if text != draft.text:
            missing = ungrounded_numbers(text, [draft.text, *facts])
            if missing:  # the model introduced a number we cannot trace to a source → discard its rewrite
                grounding.update(fallback_to_template=True, ungrounded=missing)
                text = draft.text
        return {
            "draft": text,
            "citations": [c.model_dump() for c in draft.citations],
            "grounding": grounding,
            "draft_meta": {
                "grounded": draft.grounded,
                "handoff": draft.handoff,
                "after_hours_notice": draft.after_hours_notice,
            },
            "trace": trace(
                state,
                f"compose: {len(text)} chars, {len(draft.citations)} citation(s), grounded={draft.grounded}",
            ),
        }

    def policy_gate_node(state: AgentState) -> dict:
        esc = tenant_of(state).escalation
        reasons: list[str] = []
        if inbound_of(state).message_type != "text":
            reasons.append("non_text_message")
        if state["sensitive"].get("emergency"):
            reasons.append("emergency")
        reasons += [f"sensitive:{name}" for name in state["sensitive"].get("topics", [])]
        if state["intent"] in esc.always_review_intents:
            reasons.append(state["intent"])
        if state.get("pending_action") and esc.review_bookings:
            reasons.append("booking_action")
        if state["entities"].get("booking_change"):
            reasons.append("booking_change")
        if any(
            c["name"] == "create_quote" and (c.get("result") or {}).get("over_threshold")
            for c in state["tool_calls"]
        ):
            reasons.append("quote_over_threshold")
        if state["confidence"] < esc.low_confidence_threshold and not state.get("smalltalk"):
            reasons.append("low_confidence")
        if not state["draft_meta"].get("grounded", True) and "non_text_message" not in reasons:
            reasons.append("no_grounding")
        if state["draft_meta"].get("handoff") and not reasons:
            reasons.append("handoff")
        delivery = state["delivery"]
        if reasons and delivery == "comment_public":
            delivery = "comment_private"
        verdict = f"HUMAN REVIEW {reasons}" if reasons else "auto-send"
        return {
            "review_reasons": reasons,
            "delivery": delivery,
            "trace": trace(state, f"policy_gate: {verdict}"),
        }

    def notify_hold_node(state: AgentState) -> dict:
        """Park the draft in the review queue and tell the customer a human is on it."""
        inbound, t = inbound_of(state), phraser(state)
        review_id = deps.store.create_review(
            inbound.thread_id,
            inbound.tenant_id,
            inbound.channel.value,
            inbound.user_id,
            inbound.text,
            state["draft"],
            state["review_reasons"],
            state.get("pending_action"),
        )
        if inbound.channel.is_comment:
            msg = OutboundMessage(
                tenant_id=inbound.tenant_id,
                channel=inbound.channel,
                kind="comment_reply",
                recipient_id=inbound.reply_to_id or inbound.message_id,
                text=t("public_nudge"),
                purpose="public_nudge",
            )
        else:
            msg = OutboundMessage(
                tenant_id=inbound.tenant_id,
                channel=inbound.channel,
                kind="text",
                recipient_id=inbound.user_id,
                text=t("holding", when=when_phrase(state)),
                purpose="holding",
            )
        return {
            "review_id": review_id,
            "status": "pending_review",
            "outbound": [*state["outbound"], deliver(state, msg)],
            "trace": trace(state, f"notify_hold: review {review_id} queued, holding message sent"),
        }

    def human_review_node(state: AgentState) -> dict:
        # interrupt() checkpoints the thread and returns control to the caller. The node re-runs from the
        # top when resumed with Command(resume=...), so it must stay free of side effects.
        decision = interrupt(
            {
                "review_id": state["review_id"],
                "draft": state["draft"],
                "reasons": state["review_reasons"],
                "pending_action": state.get("pending_action"),
                "customer_text": state["inbound"]["text"],
            }
        )
        return {
            "decision": decision,
            "trace": trace(state, f"human_review: {decision.get('action')} by {decision.get('reviewer')}"),
        }

    def execute_action_node(state: AgentState) -> dict:
        decision = state.get("decision") or {}
        final = (decision.get("text") or "").strip() if decision.get("action") == "edit" else ""
        final = final or state["draft"]
        calls = [ToolCall(**c) for c in state["tool_calls"]]
        action, note = state.get("pending_action"), "no pending action"
        if action:
            done = execute_tool(tool_ctx(state), ToolCall(name=action["tool"], args=action["args"]))
            booked = bool((done.result or {}).get("booked"))
            if not booked:  # e.g. the slot was taken while the draft waited for approval
                final = phraser(state)("book_failed")
            calls = [
                done.model_copy(update={"status": "executed" if booked else "error"})
                if c.status == "proposed"
                else c
                for c in calls
            ]
            note = f"{action['tool']} → {'booked' if booked else 'FAILED'}"
        return {
            "final_reply": final,
            "tool_calls": [c.model_dump(mode="json") for c in calls],
            "trace": trace(state, f"execute_action: {note}"),
        }

    def send_node(state: AgentState) -> dict:
        inbound = inbound_of(state)
        final = state.get("final_reply") or state["draft"]
        sent = list(state["outbound"])
        base = {"tenant_id": inbound.tenant_id, "channel": inbound.channel}
        comment_id = inbound.reply_to_id or inbound.message_id
        delivery = state["delivery"]
        if delivery == "dm":
            sent.append(
                deliver(state, OutboundMessage(**base, kind="text", recipient_id=inbound.user_id, text=final))
            )
        elif delivery == "comment_public":
            sent.append(
                deliver(
                    state, OutboundMessage(**base, kind="comment_reply", recipient_id=comment_id, text=final)
                )
            )
        elif delivery == "comment_private":
            if not any(m["purpose"] == "public_nudge" for m in sent):
                sent.append(
                    deliver(
                        state,
                        OutboundMessage(
                            **base,
                            kind="comment_reply",
                            recipient_id=comment_id,
                            text=phraser(state)("public_nudge"),
                            purpose="public_nudge",
                        ),
                    )
                )
            sent.append(
                deliver(
                    state, OutboundMessage(**base, kind="private_reply", recipient_id=comment_id, text=final)
                )
            )
        status = "blocked" if state["status"] == "blocked" else "sent"
        return {
            "final_reply": final,
            "outbound": sent,
            "status": status,
            "trace": trace(
                state,
                f"send: {delivery}, {len(sent) - len(state['outbound'])} message(s) via outbound adapter",
            ),
        }

    def finalize_node(state: AgentState) -> dict:
        inbound = inbound_of(state)
        rejected = (state.get("decision") or {}).get("action") == "reject"
        turns = [{"role": "user", "text": inbound.text, "at": state["now"]}]
        update: dict = {"previous_intent": state["intent"], "turn_count": state.get("turn_count", 0) + 1}
        if rejected:
            update["status"] = "rejected"
            update["tool_calls"] = [
                {**c, "status": "cancelled"} if c["status"] == "proposed" else c for c in state["tool_calls"]
            ]
        elif state.get("final_reply"):
            turns.append(
                {
                    "role": "assistant",
                    "text": state["final_reply"],
                    "at": state["now"],
                    "intent": state["intent"],
                }
            )
        booked = any(
            c["name"] == "book_appointment" and c["status"] == "executed" for c in state["tool_calls"]
        )
        if state["intent"] == Intent.BOOKING and not booked and not rejected:
            entities = state["entities"]
            update["booking_ctx"] = {
                k: entities.get(k) for k in ("date", "time", "service_sku", "party_size") if entities.get(k)
            }
        else:
            update["booking_ctx"] = {}
        return {
            **update,
            "history": turns,
            "trace": trace(state, f"finalize: status={update.get('status', state['status'])}"),
        }

    # ------------------------------------------------------------------ wiring
    graph = StateGraph(AgentState)
    for name, fn in [
        ("normalize", normalize_node),
        ("detect_language", detect_language_node),
        ("injection_guard", injection_guard_node),
        ("refuse", refuse_node),
        ("classify_intent", classify_intent_node),
        ("route", route_node),
        ("retrieve", retrieve_node),
        ("run_tools", run_tools_node),
        ("compose", compose_node),
        ("policy_gate", policy_gate_node),
        ("notify_hold", notify_hold_node),
        ("human_review", human_review_node),
        ("execute_action", execute_action_node),
        ("send", send_node),
        ("finalize", finalize_node),
    ]:
        graph.add_node(name, fn)

    graph.add_edge(START, "normalize")
    graph.add_edge("normalize", "detect_language")
    graph.add_edge("detect_language", "injection_guard")
    graph.add_conditional_edges(
        "injection_guard",
        lambda s: "refuse" if s["guard"]["flagged"] else "classify_intent",
        ["refuse", "classify_intent"],
    )
    graph.add_edge("refuse", "send")
    graph.add_edge("classify_intent", "route")
    graph.add_conditional_edges(
        "route",
        lambda s: {"knowledge": "retrieve", "tools": "run_tools"}.get(s["route"], "compose"),
        ["retrieve", "run_tools", "compose"],
    )
    graph.add_edge("retrieve", "compose")
    graph.add_edge("run_tools", "compose")
    graph.add_edge("compose", "policy_gate")
    graph.add_conditional_edges(
        "policy_gate",
        lambda s: (
            "notify_hold"
            if s["review_reasons"]
            else ("execute_action" if s.get("pending_action") else "send")
        ),
        ["notify_hold", "execute_action", "send"],
    )
    graph.add_edge("notify_hold", "human_review")
    graph.add_conditional_edges(
        "human_review",
        lambda s: "finalize" if (s.get("decision") or {}).get("action") == "reject" else "execute_action",
        ["finalize", "execute_action"],
    )
    graph.add_edge("execute_action", "send")
    graph.add_edge("send", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)


__all__ = ["Deps", "build_graph", "Channel"]
