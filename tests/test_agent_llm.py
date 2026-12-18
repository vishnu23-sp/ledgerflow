from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from groq import APIStatusError, APITimeoutError
from pydantic import ValidationError

from ledgerflow.agents.llm import GroqPlanner, LLMSettings, PlanningError, SmokeReply


def _planner(*responses, retries=1):
    client = Mock()
    client.chat.completions.create.side_effect = responses
    settings = LLMSettings(GROQ_API_KEY="test-key", GROQ_MODEL="test/model", LLM_MAX_RETRIES=retries,
                           _env_file=None)
    return GroqPlanner(settings, client, pause=Mock()), client.chat.completions.create


def _response(content='{"ready":true}', finish="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=18, completion_tokens=7))


def _status(code):
    request = httpx.Request("POST", "https://example.invalid")
    return APIStatusError("private detail", response=httpx.Response(code, request=request), body=None)


def test_provider_settings_usage_and_request_contract():
    planner, create = _planner(_response())
    result, usage = planner.generate("Return JSON.", "Health check.", SmokeReply)
    assert result.ready
    assert (usage.requests, usage.input_tokens, usage.output_tokens) == (1, 18, 7)
    assert usage.latency_ms >= 0
    assert create.call_args.kwargs["model"] == "test/model"
    assert create.call_args.kwargs["max_completion_tokens"] == planner.settings.max_tokens
    assert create.call_args.kwargs["messages"][1]["content"] == "Health check."
    assert "test-key" not in repr(planner.settings)


@pytest.mark.parametrize("first", [_status(429), APITimeoutError(httpx.Request("POST", "https://example.invalid"))])
def test_transient_failures_retry_once(first):
    planner, create = _planner(first, _response())
    assert planner.generate("Return JSON.", "Health check.", SmokeReply)[1].requests == 2
    assert create.call_count == 2
    planner.pause.assert_called_once()


@pytest.mark.parametrize(("failure", "classification"), [
    (_status(401), "authentication"), (_status(404), "provider_configuration"),
    (_response("not JSON"), "invalid_plan"), (_response('{"more":5}'), "invalid_plan"),
    (_response(finish="length"), "invalid_plan"),
])
def test_permanent_or_invalid_output_is_sanitized_and_not_retried(failure, classification):
    planner, create = _planner(failure)
    with pytest.raises(PlanningError, match=classification) as raised:
        planner.generate("Return JSON.", "Health check.", SmokeReply)
    assert raised.value.usage.requests == create.call_count == 1
    assert "private detail" not in str(raised.value)


def test_exhausted_rate_limit_and_configuration_validation(monkeypatch):
    planner, create = _planner(_status(429), _status(429))
    with pytest.raises(PlanningError, match="rate_limit"):
        planner.generate("Return JSON.", "Health check.", SmokeReply)
    assert create.call_count == 2
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        LLMSettings(_env_file=None)
    with pytest.raises(ValidationError):
        LLMSettings(GROQ_API_KEY=" ", _env_file=None)


def test_retry_after_respects_the_latency_bound():
    request = httpx.Request("POST", "https://example.invalid")
    short = APIStatusError("rate", response=httpx.Response(429, request=request, headers={"Retry-After": "1.5"}),
                           body=None)
    planner, _ = _planner(short, _response())
    assert planner.generate("Return JSON.", "Health check.", SmokeReply)[1].requests == 2
    planner.pause.assert_called_once_with(1.5)
    long = APIStatusError("rate", response=httpx.Response(429, request=request, headers={"Retry-After": "30"}),
                          body=None)
    planner, create = _planner(long)
    with pytest.raises(PlanningError, match="rate_limit"):
        planner.generate("Return JSON.", "Health check.", SmokeReply)
    assert create.call_count == 1
    planner.pause.assert_not_called()
