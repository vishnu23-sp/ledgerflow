from copy import deepcopy

import pytest

from ledgerflow.agents.answer import compose
from ledgerflow.agents.intent import ValidatedCall
from ledgerflow.agents.tools import ToolRegistry
from ledgerflow.telegram.formatting import format_evidence, format_response
from ledgerflow.telegram.input import normalize_question, report_request
from test_finance_sales import DATABASE, WORKBOOK


@pytest.mark.parametrize("raw, expected", [
    ("1. How much did Zomato pay us in October, and does it match our sales?",
     "How much did Zomato pay us in October, and does it match our sales?"),
    ("\t(12)\tWhich    outlet led sales in November？？", "Which outlet led sales in November?"),
    ("• What’s our overdue vendor balance?", "What's our overdue vendor balance?"),
    ("> 2) How much was received on 2026-10-01?!", "How much was received on 2026-10-01?"),
    ("[16-12-2026 13:15] ~ !: 2. Who do we still owe?", "Who do we still owe?"),
    ("[13:15, 16/12/2026] Manager: Show bill INV-01/24-A.", "Show bill INV-01/24-A."),
    ("16/12/2026, 13:15 - Manager: Show 1,20,126.12 for invoice 12A.", "Show 1,20,126.12 for invoice 12A."),
    ("Question: “Which outlets made the most sales?”", "Which outlets made the most sales?"),
    ("**What about October?**", "What about October?"),
    ("1.25 lakh in sales on 12. November for VEND-001?", "1.25 lakh in sales on 12. November for VEND-001?"),
    ("12. November sales, please.", "12. November sales, please."),
    ("Show variances > ₹1,000 and ≤ −₹300.25 for OUT-003.", "Show variances > ₹1,000 and ≤ −₹300.25 for OUT-003."),
    ("Add ₹1,20,126.12 on\r\n2026-12-01 against INV-07/24.", "Add ₹1,20,126.12 on 2026-12-01 against INV-07/24."),
])
def test_chat_cleanup_preserves_financial_identifiers_dates_and_numbers(raw, expected):
    result = normalize_question(raw)
    assert result.issue is None and result.question == expected


def test_copied_conversation_requires_one_question():
    pasted = "[16-12-2026 13:15] Manager: What was our balance?\n[16-12-2026 13:16] LedgerFlow: Here it is."
    result = normalize_question(pasted)
    assert result.issue == "multiple_messages" and not result.question


@pytest.mark.parametrize("question, expected", [
    ("Could you show me the supporting evidence for the previous answer?", "evidence"),
    ("Where did that figure come from?", "evidence"),
    ("How did you calculate that?", "details"),
    ("Please give me the full breakdown.", "details"),
    ("Explain how net sales compare with Swiggy.", None),
    ("Show evidence for Summary row 3.", None),
    ("Show me the source evidence for October payouts.", None),
])
def test_presentation_followups_are_bounded_to_the_current_report(question, expected):
    assert report_request(normalize_question(question).question) == expected


@pytest.fixture(scope="module")
def registry():
    if not DATABASE.is_file() or not WORKBOOK.is_file():
        pytest.skip("Verified workbook fixtures required.")
    return ToolRegistry(DATABASE, WORKBOOK)


@pytest.mark.parametrize(("tool", "args", "question", "expected", "detailed"), [
    ("sales", {"period": "2026-10"}, "What were October sales?", "₹1,63,75,119.00", "POS"),
    ("outlets", {"period": "2026-11", "leaders_only": True}, "Which branch performed best?",
     "Koramangala led by net sales", "Net sales contribution"),
    ("aggregator", {"period": "2026-10", "platforms": ["zomato"], "view": "sales_and_paid"},
     "How do payouts compare with sales?", "₹23,00,066.65", "Recorded settlement receipts"),
    ("payables", {"view": "outstanding_vendors"}, "Which suppliers do we still owe?",
     "₹42,11,215.50 across 41 vendors", "Recorded cumulative payments"),
    ("ageing", {}, "How much is past due?", "₹18,60,082.70 is overdue across 39 invoices", "Unclassified outstanding"),
    ("bank", {}, "What is our closing bank balance?", "Closing balance — ₹1,91,65,031.95", "Posted credits"),
    ("tender_variance", {}, "Is the cash and UPI tally off?", "short by ₹12,370.00", "Tender offsets"),
    ("cash_flow", {"scenario": "scheduled_and_overdue"}, "What if we pay the overdue bills?",
     "₹1,73,11,365.24", "Minimum simulated daily balance"),
    ("verify", {}, "Check the figures against the workbook.", "36 of 36 workbook checks matched", "Checks run"),
    ("source", {"references": [{"worksheet": "Summary", "row": 3}]}, "Show the citation.",
     "Workbook rows found — 1", "stored cells"),
])
def test_all_financial_tools_preserve_verified_details_and_condense_the_default(registry, tool, args, question,
                                                                       expected, detailed):
    result = registry.invoke(tool, args)
    assert result.status == "ok" and registry.validate_sources([result])
    original = deepcopy(result.model_dump())
    answer = compose((result,), False)
    call = ValidatedCall(tool, registry.prepare(tool, args))
    reply = format_response(answer, calls=(call,), question=question)
    summary = "\n".join(reply.messages)
    complete = "\n".join(part for page in reply.detail_pages for part in page)
    assert expected in summary
    assert "Workbook evidence" in summary and "/details" in summary
    assert "Source records" not in summary and "at offset" not in summary
    assert "Methodology" not in summary and "review_required" not in summary
    assert detailed.casefold() in complete.casefold()
    assert len(summary) < len(complete)
    assert result.model_dump() == original
    assert format_evidence(answer, (call,)) and any(
        f"{ref.worksheet}!{ref.row}" in "\n".join(format_evidence(answer, (call,))) for ref in result.evidence
    )


def test_payout_summary_retains_real_discrepancies_without_dumping_row_records(registry):
    arguments = {"platforms": ["zomato"], "period": "2026-10", "view": "sales_and_paid"}
    result = registry.invoke("aggregator", arguments)
    reply = format_response(compose((result,), True),
                            calls=(ValidatedCall("aggregator", registry.prepare("aggregator", arguments)),),
                            question="Does the payout match what we sold?")
    summary = "\n".join(reply.messages)
    assert len(summary) < 740
    for amount in ("₹23,00,066.65", "₹24,20,192.77", "₹28,83,611.00", "₹1,20,126.12", "₹1,18,926.12", "₹1,200.00"):
        assert amount in summary
    assert "Payout dates · October 2026" in summary
    assert "Some advertising charges and tax withheld cannot be split across sales dates." in summary
    assert "Aggregator payouts!61" in summary and "Aggregator payouts!125" in summary
    assert "Zomato Whitefield" not in summary and "Recorded settlement receipts" not in summary
    assert "Zomato Whitefield" in "\n".join(part for page in reply.detail_pages for part in page)
