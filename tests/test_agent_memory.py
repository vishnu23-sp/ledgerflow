from decimal import Decimal
from uuid import uuid4

import pytest

from ledgerflow.agents.graph import FinancialAgent
from ledgerflow.agents.memory import Checkpoint, ConversationAccessError, ConversationStore, Session
from ledgerflow.agents.tools import ToolRegistry
from test_agent_workflow import ScriptedPlanner, call, facts, month
from test_finance_sales import DATABASE, WORKBOOK


@pytest.fixture
def memory(tmp_path):
    return ConversationStore(tmp_path / "turns.sqlite3", history_limit=3)


@pytest.fixture
def registry():
    if not DATABASE.is_file() or not WORKBOOK.is_file():
        pytest.skip("Verified financial workbook and database required.")
    return ToolRegistry(DATABASE, WORKBOOK)


def test_owner_binding_history_limit_and_reset(memory):
    owner = memory.create()
    other = memory.create(owner.owner_id)
    wrong_owner = Session(uuid4(), owner.conversation_id)
    frame = Checkpoint(workbook_id="snapshot", intent="financial", status="answered")
    for attempt in (memory.latest, memory.history, memory.reset, lambda s: memory.append(s, 0, frame)):
        with pytest.raises(ConversationAccessError):
            attempt(wrong_owner)
    for revision in range(4):
        memory.append(owner, revision, frame)
    assert len(memory.history(owner)) == 3
    assert memory.history(other) == ()
    revision, _ = memory.latest(owner)
    memory.reset(owner)
    assert memory.history(owner) == ()
    with pytest.raises(ConversationAccessError):
        memory.append(owner, revision, frame)
    assert memory.latest(owner)[1] is None


def test_restart_month_override_compare_and_replay_evidence(memory, registry):
    session = memory.create()
    first = ScriptedPlanner(call("sales", period=month(11)))
    agent = FinancialAgent(first, registry, memory=memory)
    assert agent.ask("Show net sales in November.", session=session).evidence_verified
    persisted = ConversationStore(memory.path, history_limit=3)
    planner = ScriptedPlanner()
    restarted = FinancialAgent(planner, registry, memory=persisted)
    october = restarted.ask("What about October?", session=session)
    assert facts(october.answer.sections[0])["Net sales"] == Decimal("16375119")
    comparison = restarted.ask("Compare that with September.", session=session)
    assert facts(comparison.answer.sections[0])["Baseline net sales"] == Decimal("14578649")
    evidence = restarted.ask("Show me the supporting evidence.", session=session)
    assert evidence.answer.show_evidence and evidence.evidence_verified and evidence.tool_calls == 1
    assert planner.requests == []
    assert "16375119" not in persisted.history(session)[-1].model_dump_json()


def test_rank_context_switch_and_session_isolation(memory, registry):
    session, other = memory.create(), memory.create()
    first = ScriptedPlanner(call("outlets", period=month(11), leaders_only=True))
    agent = FinancialAgent(first, registry, memory=memory)
    assert agent.ask("Top branch in November?", session=session).answer.sections[0].rows[0].label == "Koramangala"
    assert agent.ask("Show the second-best outlet.", session=other).answer.status == "clarification"
    assert agent.ask("Show the second-best outlet.", session=session).answer.sections[0].rows[0].label == "Indiranagar"
    switch = ScriptedPlanner(call("sales", period=month(9), group="channel"))
    new_agent = FinancialAgent(switch, registry, memory=memory)
    result = new_agent.ask("Break down sales by channel in September.", session=session)
    assert result.tools == ("sales",)
    assert not new_agent.ask("Show the second-best outlet.", session=session).answer.sections
    assert len(first.requests) == len(switch.requests) == 1
    memory.reset(session)
    assert new_agent.ask("What about October?", session=session).answer.status == "clarification"


def test_vendor_followups_recompute_existing_invoice_scope(memory, registry):
    session = memory.create()
    planner = ScriptedPlanner(call("payables"))
    agent = FinancialAgent(planner, registry, memory=memory)
    agent.ask("Show our outstanding vendor balances.", session=session)
    overdue = agent.ask("How much of that is overdue?", session=session)
    assert facts(overdue.answer.sections[0])["Overdue outstanding"] == Decimal("1860082.70")
    agent.ask("Show our outstanding vendor balances.", session=session)
    scenario = agent.ask("What if we pay those vendors?", session=session)
    assert scenario.tools == ("cash_flow",)
    values = facts(scenario.answer.sections[0])
    assert values["Simulated outflows"] == Decimal("4211215.50")
    assert scenario.evidence_verified


def test_payment_followup_clarifies_a_truncated_vendor_selection(memory, registry):
    session = memory.create()
    planner = ScriptedPlanner(call("payables", view="outstanding_vendors", limit=2))
    agent = FinancialAgent(planner, registry, memory=memory)
    agent.ask("Show the top two vendors with outstanding balances.", session=session)
    result = agent.ask("What if we pay those vendors?", session=session)
    assert result.answer.status == "clarification" and result.tool_calls == 0


def test_aggregator_followup_preserves_dates_and_compares_counterpart(memory, registry):
    session = memory.create()
    planner = ScriptedPlanner(call("aggregator", period=month(10), platforms=["zomato"], basis="payout_date"))
    agent = FinancialAgent(planner, registry, memory=memory)
    agent.ask("How much did we receive from Zomato in October?", session=session)
    comparison = agent.ask("Now compare it with Swiggy.", session=session)
    assert comparison.tools == ("aggregator", "aggregator") and comparison.usage.requests == 0
    assert [dict(item.filters)["platforms"] for item in comparison.answer.sections] == [("zomato",), ("swiggy",)]
    assert comparison.answer.sections[0].start == comparison.answer.sections[1].start
    assert agent.ask("What about November?", session=session).answer.status == "clarification"
