"""Validated local Telegram configuration."""

import json
import re
from typing import Annotated

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class TelegramSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    token: SecretStr = Field(validation_alias="TELEGRAM_BOT_TOKEN")
    allowed_user_ids: Annotated[frozenset[int], NoDecode] = Field(validation_alias="TELEGRAM_ALLOWED_USER_IDS")
    request_timeout: float = Field(12, gt=0, le=60, validation_alias="TELEGRAM_REQUEST_TIMEOUT")
    connect_timeout: float | None = Field(None, gt=0, le=60, validation_alias="TELEGRAM_CONNECT_TIMEOUT")
    read_timeout: float | None = Field(None, gt=0, le=60, validation_alias="TELEGRAM_READ_TIMEOUT")
    max_retries: int = Field(2, ge=0, le=5, validation_alias="TELEGRAM_MAX_RETRIES")
    retry_base_delay: float = Field(0.5, gt=0, le=5, validation_alias="TELEGRAM_RETRY_BASE_DELAY")
    retry_max_delay: float = Field(12, gt=0, le=60, validation_alias="TELEGRAM_RETRY_MAX_DELAY")
    poll_failure_limit: int = Field(3, ge=1, le=5, validation_alias="TELEGRAM_POLL_FAILURE_LIMIT")
    max_concurrent_requests: int = Field(3, ge=1, le=12, validation_alias="TELEGRAM_MAX_CONCURRENT_REQUESTS")
    max_voice_seconds: int = Field(60, ge=1, le=300, validation_alias="TELEGRAM_MAX_VOICE_SECONDS")
    max_voice_bytes: int = Field(2_097_152, ge=1, le=20_000_000, validation_alias="TELEGRAM_MAX_VOICE_BYTES")
    transcription_model: str = Field("whisper-large-v3-turbo", pattern=r"^[a-zA-Z0-9_./-]+$",
                                     validation_alias="GROQ_TRANSCRIPTION_MODEL")

    @field_validator("token")
    @classmethod
    def valid_token(cls, token: SecretStr) -> SecretStr:
        if not re.fullmatch(r"[1-9][0-9]*:[A-Za-z0-9_-]+", token.get_secret_value()):
            raise ValueError("Provide a Telegram Bot API token.")
        return token

    @field_validator("allowed_user_ids", mode="before")
    @classmethod
    def parse_ids(cls, value) -> frozenset[int]:
        if isinstance(value, str):
            value = value.strip()
            value = json.loads(value) if value.startswith("[") else value.split(",")
        if not isinstance(value, (list, tuple, set, frozenset)):
            raise ValueError("Supply a nonempty list of numeric Telegram user IDs.")
        ids = set()
        for item in value:
            text = str(item).strip()
            if not re.fullmatch(r"[1-9][0-9]{0,15}", text) or int(text) >= 2**52:
                raise ValueError("The allowlist accepts positive numeric Telegram user IDs.")
            ids.add(int(text))
        if not ids or len(ids) > 100:
            raise ValueError("Supply between one and 100 allowed Telegram user IDs.")
        return frozenset(ids)
