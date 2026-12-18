"""Opt-in complex request evaluation against the configured Groq model."""

import argparse
import hashlib
import json
from pathlib import Path
from time import sleep

import pymupdf

from ledgerflow.agents.graph import FinancialAgent
from ledgerflow.agents.llm import GroqPlanner, LLMSettings
from ledgerflow.agents.tools import ToolRegistry
from ledgerflow.reports.intent import parse_report_request
from ledgerflow.reports.service import Reports

registry = ToolRegistry(Path('data/processed/ledgerflow.duckdb'), Path('data/raw/restaurant_financial_data.xlsx'))
planner = GroqPlanner(LLMSettings())
agent = FinancialAgent(planner, registry)
cases = (
    ('channels_pdf', 'Compare Swiggy and Zomato by net sales last month; include bank closing balance. Attach the analysis as a PDF, please.', ('sales', 'bank'), True),
    ('relative_pdf', "Create a detailed PDF with yesterday's net sales and scheduled cash flow for the next seven days.", ('sales', 'cash_flow'), True),
    ('dependent_outlet', 'Rank outlets by October net sales, then return only September gross sales for the outlet that ranked first.', ('outlets', 'sales'), False),
    ('six_domains', 'Give me a PDF with November net sales, best outlets, October Zomato payouts, outstanding vendors, overdue invoices and the bank balance.', ('sales', 'outlets', 'aggregator', 'payables', 'ageing', 'bank'), True),
    ('direct_evidence', 'List November UPI variances with supporting evidence, plus September bank credits.', ('tender_variance', 'bank'), False),
    ('separate_periods', 'Compare October and November gross sales just at Whitefield and give me a detailed PDF.', ('sales',), True),
    ('outside_dependent', 'Find the top outlet by August 2026 net sales and then retrieve its September net sales.', (), False),
)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case', action='append', choices=[case[0] for case in cases])
parser.add_argument('--output', type=Path, default=Path('outputs/complex-live-evaluation.json'))
options = parser.parse_args()
output = []
for index, (key, question, expected, document) in enumerate(case for case in cases if not options.case or case[0] in options.case):
    if index:
        sleep(18)
    request = parse_report_request(question)
    turn = agent.ask(request.question if request else question, document=bool(request),
                     document_mode=request.presentation if request else None, original_question=question)
    entry = dict(case=key, model=planner.settings.model, routed_pdf=bool(request), status=turn.answer.status, error=turn.error_category,
                 expected=expected, exact_tools=set(expected) == set(turn.tools), tools=turn.tools,
                 calls=turn.tool_calls, llm_calls=turn.usage.requests, input_tokens=turn.usage.input_tokens,
                 output_tokens=turn.usage.output_tokens, latency_ms=round(turn.total_latency_ms, 1),
                 objective_coverage=len(set(expected) & set(turn.tools)), requested_objectives=len(expected),
                 evidence_verified=turn.evidence_verified, request_id=turn.request_id,
                 sections=[dict(period=str((str(s.start), str(s.end))), filters=s.filters, rows=len(s.rows),
                                labels=[r.label for r in s.rows[:8]], evidence=len(s.evidence),
                                facts={f.label:str(f.value) for f in s.facts[:7]}) for s in turn.answer.sections])
    if request and turn.evidence_verified:
        try:
            report = Reports(registry).make(turn.answer, turn.calls, request.question, request.presentation)
            entry['pdf_sha256'] = hashlib.sha256(report.pdf).hexdigest()
            entry['pdf_bytes'] = len(report.pdf)
            with pymupdf.open(stream=report.pdf, filetype='pdf') as pdf:
                entry['pdf_pages'] = len(pdf)
                entry['pdf_section_count'] = sum(page.get_text().count('Verification status:') for page in pdf)
        except Exception as error:
            entry['pdf_error'] = type(error).__name__
    entry['transport_expectation'] = bool(request) == document
    output.append(entry)
    options.output.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in entry.items() if k != 'sections'}), flush=True)
