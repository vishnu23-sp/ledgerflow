"""Structured planning over Groq with bounded, measurable requests."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from math import isfinite
import logging
import re
from time import perf_counter, sleep
from typing import Protocol

from groq import APIConnectionError, APIResponseValidationError, APIStatusError, Groq
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


log = logging.getLogger(__name__)


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    api_key: SecretStr = Field(validation_alias="GROQ_API_KEY")
    model: str = Field("openai/gpt-oss-20b", validation_alias="GROQ_MODEL", min_length=1)
    temperature: float = Field(0.1, validation_alias="LLM_TEMPERATURE", ge=0, le=1)
    max_tokens: int = Field(2048, validation_alias="LLM_MAX_TOKENS", ge=128, le=4096)
    timeout: float = Field(15, validation_alias="LLM_TIMEOUT", gt=0, le=60)
    max_retries: int = Field(1, validation_alias="LLM_MAX_RETRIES", ge=0, le=2)

    @field_validator("api_key")
    @classmethod
    def key_present(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("A Groq API key is required.")
        return value

    @field_validator("model")
    @classmethod
    def valid_model_name(cls, value: str) -> str:
        if not value.strip() or any(character.isspace() for character in value):
            raise ValueError("Supply a Groq model identifier.")
        return value


@dataclass(frozen=True)
class Usage:
    requests: int
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None


class PlanningError(Exception):
    def __init__(self, code: str, usage: Usage, issues: tuple[str, ...] = ()):
        super().__init__(code)
        self.usage = usage
        self.issues = issues


def schema_issues(error: ValidationError) -> tuple[str, ...]:
    known = {"intent", "calls", "tool", "arguments", "reason", "include_evidence", "period", "baseline",
             "kind", "start", "end", "month", "year", "metric", "metrics", "group", "outlets", "vendors",
             "platforms", "channels", "days", "scenario", "events", "rank", "view", "order", "limit",
             "scope", "payables_scope", "references", "worksheet", "row", "operation_id", "depends_on", "objective"}
    return tuple(dict.fromkeys(
        f"{'.'.join(str(part) for part in item['loc'] if isinstance(part, int) or part in known) or 'root'} ({item['type']})"
        for item in error.errors(include_input=False, include_context=False, include_url=False)[:8]
    ))


class Planner(Protocol):
    def generate[T: BaseModel](self, instructions: str, question: str, schema: type[T]) -> tuple[T, Usage]: ...


class GroqPlanner:
    def __init__(self, settings: LLMSettings, client: Groq | None = None,
                 pause: Callable[[float], None] = sleep):
        self.settings = settings
        self.client = client if client is not None else Groq(
            api_key=settings.api_key.get_secret_value(), timeout=settings.timeout, max_retries=0,
        )
        self.pause = pause
        self.tool_names: tuple[str, ...] = ()

    def _retry_delay(self, error: APIStatusError, attempt: int) -> float | None:
        header = error.response.headers.get("retry-after")
        if header is None:
            return 0.25 * attempt
        try:
            delay = float(header)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(header)
                delay = (retry_at - datetime.now(timezone.utc)).total_seconds()
            except (ValueError, TypeError, OverflowError):
                return 0.25 * attempt
        if not isfinite(delay) or delay > min(self.settings.timeout, 5):
            return None
        return max(0.25 * attempt, delay)

    def generate[T: BaseModel](self, instructions: str, question: str, schema: type[T], *,
                                constrained_output: bool = True) -> tuple[T, Usage]:
        started = perf_counter()
        gpt_oss = self.settings.model in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}
        schema_factory = getattr(schema, "provider_schema", None)
        constrained = constrained_output and gpt_oss and self.tool_names and callable(schema_factory)
        response_format = ({"type": "json_schema", "json_schema": {
            "name": "financial_plan", "strict": True, "schema": schema_factory(self.tool_names),
        }} if constrained else {"type": "json_object"})
        if constrained:
            instructions += ("\nEach call must contain tool, arguments, objective, operation_id, and depends_on. "
                             "Use null for an unused objective or operation_id and [] for no dependencies. "
                             "Put those fields beside arguments. Encode only the tool filters in the arguments JSON string. "
                             "Use \"{}\" for an operation with no filters.")
        for attempt in range(1, self.settings.max_retries + 2):
            try:
                response = self.client.chat.completions.create(
                    model=self.settings.model,
                    messages=[
                        {"role": "system", "content": instructions},
                        {"role": "user", "content": question},
                    ],
                    response_format=response_format,
                    temperature=self.settings.temperature,
                    max_completion_tokens=self.settings.max_tokens,
                    timeout=self.settings.timeout,
                    **({"reasoning_effort": "low", "include_reasoning": False} if gpt_oss else {}),
                )
            except APIStatusError as error:
                code = error.status_code
                if code == 429:
                    limits = {name: value for name in ("retry-after", "x-ratelimit-remaining-requests",
                              "x-ratelimit-remaining-tokens", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens")
                              if (value := error.response.headers.get(name)) and re.fullmatch(r"[0-9hms.d ]{1,30}", value)}
                    log.warning("Groq request rate-limited attempt=%s limits=%s", attempt, limits)
                body = error.body if isinstance(error.body, dict) else {}
                details = body.get("error", body)
                provider_code = details.get("code") if isinstance(details, dict) else None
                if code == 400 and provider_code in {"json_validate_failed", "json_validation_failed", "failed_generation"}:
                    raise PlanningError("invalid_plan", Usage(attempt, (perf_counter() - started) * 1000),
                                        ("provider rejected the generated plan schema",)) from None
                transient = code in {408, 429} or code >= 500
                if transient and attempt <= self.settings.max_retries:
                    delay = self._retry_delay(error, attempt)
                    if delay is not None:
                        self.pause(delay)
                        continue
                reason = {401: "authentication", 403: "authentication", 429: "rate_limit"}.get(
                    code, "provider_unavailable" if transient else "provider_configuration",
                )
                raise PlanningError(reason, Usage(attempt, (perf_counter() - started) * 1000)) from None
            except APIConnectionError:
                if attempt <= self.settings.max_retries:
                    self.pause(0.25 * attempt)
                    continue
                raise PlanningError("network", Usage(attempt, (perf_counter() - started) * 1000)) from None
            except APIResponseValidationError:
                raise PlanningError("invalid_plan", Usage(attempt, (perf_counter() - started) * 1000),
                                    ("provider returned an invalid structured response",)) from None
            usage = Usage(attempt, (perf_counter() - started) * 1000,
                          getattr(response.usage, "prompt_tokens", None),
                          getattr(response.usage, "completion_tokens", None))
            try:
                choice = response.choices[0]
                if choice.finish_reason != "stop":
                    raise ValueError("Incomplete model response.")
                parsed = schema.model_validate_json(choice.message.content or "")
                if getattr(parsed, "intent", None) == "financial" and not getattr(parsed, "calls", None):
                    raise PlanningError("invalid_plan", usage, ("calls must contain a tool for financial intent",))
                return parsed, usage
            except ValidationError as error:
                raise PlanningError("invalid_plan", usage, schema_issues(error)) from None
            except (ValueError, IndexError):
                raise PlanningError("invalid_plan", usage, ("incomplete or missing JSON object",)) from None
        raise AssertionError("The bounded provider loop must return or raise.")

    def repair[T: BaseModel](self, instructions: str, question: str, schema: type[T],
                             issues: tuple[str, ...]) -> tuple[T, Usage]:
        correction = ("\nThe prior response failed validation. Return one JSON object matching the schema. "
                      "Keep the user's financial scope and answer format separate. Correct these schema diagnostics: "
                      + ", ".join(issues))
        # The same local plan and argument validators apply to this bounded recovery.
        strict_rejected = "provider rejected the generated plan schema" in issues
        if strict_rejected:
            correction += " Supply the calls as JSON objects with typed argument objects."
        return self.generate(instructions + correction, question, schema, constrained_output=not strict_rejected)


class SmokeReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ready: bool


def smoke_check(settings: LLMSettings) -> Usage:
    """Check listing and structured inference with a nonfinancial prompt."""
    planner = GroqPlanner(settings)
    available = planner.client.models.list()
    if settings.model not in {model.id for model in available.data}:
        raise ValueError("The configured model was not listed.")
    reply, usage = planner.generate('Return a JSON object with boolean field "ready" set to true.',
                                    "Health check.", SmokeReply)
    if not reply.ready:
        raise ValueError("Unexpected health response.")
    return usage
