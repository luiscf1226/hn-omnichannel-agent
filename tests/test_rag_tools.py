from datetime import datetime

from hn_agent.compose import ungrounded_numbers
from hn_agent.models import InboundMessage, ToolCall
from hn_agent.rag import KnowledgeBase
from hn_agent.settings import REPO_ROOT
from hn_agent.store import AppStore
from hn_agent.tenants import load_tenant
from hn_agent.text import normalize
from hn_agent.tools import TOOLS, ToolContext, execute_tool, tool_schemas

CLINIC = load_tenant(REPO_ROOT / "tenants" / "clinica-santa-lucia.yaml")
RESTAURANT = load_tenant(REPO_ROOT / "tenants" / "baleadas-dona-tencha.yaml")
NOW = datetime.fromisoformat("2026-03-02T10:00").replace(tzinfo=CLINIC.tz)


def _ctx(tenant=CLINIC, store=None) -> ToolContext:
    inbound = InboundMessage(tenant_id=tenant.id, channel="whatsapp", user_id="u1", text="x", message_id="m1")
    return ToolContext(tenant, KnowledgeBase(tenant), store or AppStore(), inbound, NOW)


def test_retrieval_finds_the_right_chunk_despite_slang_and_typos():
    kb = KnowledgeBase(CLINIC)
    for query, source in [
        ("atienden cipotes?", "faq:ninos"),
        ("aseptan targeta?", "faq:pagos"),
        ("do you have parking?", "faq:parqueo"),
        ("puedo cancelar mi cita", "doc:politicas.md#cancelacion-y-reprogramacion-de-citas"),
    ]:
        hits = kb.search(normalize(query).canon, k=1)
        assert hits[0].chunk.source_id == source, query
        assert hits[0].score >= 0.15


def test_retrieval_scores_unrelated_questions_low():
    kb = KnowledgeBase(CLINIC)
    for query in ["quien gano el partido ayer", "venden pizza?", "hacen cirugia plastica?"]:
        assert kb.search(normalize(query).canon, k=1)[0].score < 0.15, query


def test_knowledge_bases_are_isolated_per_tenant():
    clinic_ids = set(KnowledgeBase(CLINIC).by_id)
    restaurant_ids = set(KnowledgeBase(RESTAURANT).by_id)
    assert "catalog:baleada-sencilla" in restaurant_ids and "catalog:baleada-sencilla" not in clinic_ids
    assert not any("baleada" in c.text.lower() for c in KnowledgeBase(CLINIC).chunks)


def test_markdown_docs_are_chunked_by_section():
    kb = KnowledgeBase(CLINIC)
    docs = [c for c in kb.chunks if c.source_id.startswith("doc:")]
    assert len(docs) == 5 and all("#" in c.source_id for c in docs)


def test_create_quote_totals_and_threshold_flag():
    done = execute_tool(
        _ctx(RESTAURANT),
        ToolCall(
            name="create_quote",
            args={"items": [{"sku": "baleada-con-todo", "qty": 3}, {"sku": "refresco-natural", "qty": 2}]},
        ),
    )
    assert done.status == "ok" and done.result["total_hnl"] == 225 and not done.result["over_threshold"]
    big = execute_tool(
        _ctx(RESTAURANT), ToolCall(name="create_quote", args={"items": [{"sku": "bandeja-50", "qty": 3}]})
    )
    assert big.result["total_hnl"] == 3300 and big.result["over_threshold"]


def test_tool_arguments_are_schema_validated():
    bad = execute_tool(
        _ctx(), ToolCall(name="create_quote", args={"items": [{"sku": "hemograma", "qty": 0}]})
    )
    assert bad.status == "error" and bad.result["error"] == "invalid arguments"
    assert execute_tool(_ctx(), ToolCall(name="drop_database", args={})).status == "error"
    assert {s["name"] for s in tool_schemas()} == set(TOOLS)
    assert TOOLS["book_appointment"].requires_approval


def test_availability_and_double_booking_protection():
    store = AppStore()
    ctx = _ctx(store=store)
    avail = execute_tool(
        ctx, ToolCall(name="check_availability", args={"date": "2026-03-03", "time": "10:00"})
    ).result
    assert (
        avail["requested_available"]
        and avail["slots"][0] == "08:00"
        and avail["service"]["sku"] == "consulta-general"
    )
    args = {"service_sku": "consulta-general", "start": "2026-03-03T10:00:00-06:00"}
    assert execute_tool(ctx, ToolCall(name="book_appointment", args=args)).result["booked"]
    again = execute_tool(ctx, ToolCall(name="book_appointment", args=args)).result
    assert again == {"booked": False, "reason": "slot_unavailable"}
    after = execute_tool(
        ctx, ToolCall(name="check_availability", args={"date": "2026-03-03", "time": "10:00"})
    ).result
    assert not after["requested_available"] and "10:00" not in after["slots"]


def test_availability_skips_past_slots_and_closed_days():
    ctx = _ctx()
    today = execute_tool(ctx, ToolCall(name="check_availability", args={"date": "2026-03-02"})).result
    assert today["slots"][0] == "10:30"  # now is 10:00 → earlier slots are gone
    sunday = execute_tool(ctx, ToolCall(name="check_availability", args={"date": "2026-03-08"})).result
    assert sunday["slots"] == [] and sunday["next_date"] == "2026-03-09"


def test_ungrounded_numbers_detects_invented_prices():
    sources = ["Consulta general: L 500.00 por consulta", "abrimos 8:00 AM"]
    assert ungrounded_numbers("La consulta cuesta L 500 y abrimos a las 8:00", sources) == []
    assert ungrounded_numbers("La consulta cuesta L 450", sources) == ["450"]
