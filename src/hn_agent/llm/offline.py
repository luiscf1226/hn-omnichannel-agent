"""Default provider: deterministic rules + local embeddings. No network, no API keys."""

from __future__ import annotations

from ..models import Intent, IntentResult, ToolCall
from ..nlu import classify_intent
from .base import ClassifyRequest, ComposeRequest, LLMProvider, PlanRequest


def plan_tools_with_rules(req: PlanRequest) -> list[ToolCall]:
    """Map intent + extracted entities to schema-validated tool calls."""
    entities = req.entities
    if req.intent == Intent.QUOTE:
        if entities.get("items"):
            return [
                ToolCall(
                    name="create_quote",
                    args={"items": [{"sku": i["sku"], "qty": i["qty"]} for i in entities["items"]]},
                )
            ]
        return [ToolCall(name="search_catalog", args={"query": req.canon})]
    if req.intent == Intent.BOOKING:
        bookable = [i["sku"] for i in entities.get("items", []) if req.tenant.item(i["sku"]).bookable]
        args = {
            "date": entities.get("date"),
            "time": entities.get("time"),
            "service_sku": bookable[0] if bookable else entities.get("service_sku"),
        }
        return [ToolCall(name="check_availability", args={k: v for k, v in args.items() if v})]
    if req.intent == Intent.COMPLAINT:
        severity = "high" if entities.get("emergency") or entities.get("human_requested") else "normal"
        return [
            ToolCall(
                name="create_ticket",
                args={"summary": req.text.strip()[:480] or "(sin texto)", "severity": severity},
            )
        ]
    return []


class OfflineProvider(LLMProvider):
    name = "offline"

    def classify(self, req: ClassifyRequest) -> IntentResult:
        return classify_intent(req.canon, req.previous_intent, req.has_slots)

    def plan_tools(self, req: PlanRequest) -> list[ToolCall]:
        return plan_tools_with_rules(req)

    def compose(self, req: ComposeRequest) -> str:
        return req.template_draft
