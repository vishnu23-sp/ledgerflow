"""Validate supported Telegram voice notes and transcribe English with Groq."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from math import isfinite
from time import perf_counter

from groq import APIConnectionError, APIResponseValidationError, APIStatusError
from telegram import Bot, File, Voice
from telegram.error import BadRequest

from ledgerflow.agents.cancellation import TurnCancellation
from ledgerflow.agents.llm import GroqPlanner
from ledgerflow.telegram.config import TelegramSettings
from ledgerflow.telegram.transport import ApiCalls, TelegramHTTPError


_VOICE_MIME_TYPES = {"audio/ogg", "audio/opus", "application/ogg", "audio/mpeg", "audio/mp3",
                     "audio/mp4", "audio/m4a", "audio/x-m4a", "application/octet-stream"}


class BadVoice(ValueError):
    pass


def _audio_type(audio: bytes | bytearray) -> tuple[str, str]:
    if len(audio) >= 32 and audio.startswith(b"OggS\x00") and b"OpusHead" in audio[:64]:
        return "ogg", "audio/ogg"
    if len(audio) >= 16 and audio[4:8] == b"ftyp" and audio[8:12] in (b"M4A ", b"isom", b"mp42", b"mp41"):
        return "m4a", "audio/mp4"
    if len(audio) >= 4 and audio[0] == 0xFF and audio[1] & 0xE0 == 0xE0 and audio[1] & 0x06:
        return "mp3", "audio/mpeg"
    if len(audio) >= 10 and audio.startswith(b"ID3") and all(byte < 128 for byte in audio[6:10]):
        header_size = sum(byte << shift for byte, shift in zip(audio[6:10], (21, 14, 7, 0)))
        if len(audio) > 10 + header_size:
            return "mp3", "audio/mpeg"
    raise BadVoice("I could not read this audio. Send a fresh Telegram voice note or type the question.")


@dataclass(frozen=True)
class Transcript:
    text: str
    elapsed_ms: float
    requests: int
    uncertain: bool = False
    error: str | None = None


class GroqTranscriber:
    def __init__(self, planner: GroqPlanner, model: str):
        self.planner = planner
        self.model = model

    def transcribe(self, audio: bytes) -> Transcript:
        started = perf_counter()
        extension, mime_type = _audio_type(audio)

        def elapsed() -> float:
            return (perf_counter() - started) * 1000
        config = self.planner.settings
        for attempt in range(1, config.max_retries + 2):
            try:
                response = self.planner.client.audio.transcriptions.create(
                    file=(f"voice.{extension}", audio, mime_type), model=self.model,
                    language="en", temperature=0, response_format="verbose_json",
                    prompt="An English restaurant finance question. Preserve dates, numbers and names such as Zomato and Swiggy.",
                    timeout=config.timeout,
                )
            except APIStatusError as error:
                if attempt <= config.max_retries and (error.status_code in {408, 429} or error.status_code >= 500):
                    delay = self.planner._retry_delay(error, attempt)
                    if delay is not None:
                        self.planner.pause(delay)
                        continue
                category = {400: "voice_invalid_media", 401: "voice_authentication", 403: "voice_authentication",
                            408: "voice_network", 413: "voice_invalid_media", 415: "voice_invalid_media",
                            422: "voice_invalid_media", 429: "voice_rate_limit"}.get(error.status_code, "voice_provider")
                return Transcript("", elapsed(), attempt, error=category)
            except APIConnectionError:
                if attempt <= config.max_retries:
                    self.planner.pause(0.25 * attempt)
                    continue
                return Transcript("", elapsed(), attempt, error="voice_network")
            except APIResponseValidationError:
                return Transcript("", elapsed(), attempt, error="voice_invalid_response")
            raw = getattr(response, "text", None)
            text = " ".join(raw.split()) if isinstance(raw, str) else ""
            parts = getattr(response, "segments", None) or ()
            uncertain = not text or len(text) > 2000 or not parts or any(_unclear(part) for part in parts)
            return Transcript(text if len(text) <= 2000 else "", elapsed(), attempt, uncertain=uncertain)
        raise AssertionError("The bounded transcription did not complete.")


def _unclear(segment) -> bool:
    if isinstance(segment, Mapping):
        data = segment
    elif hasattr(segment, "model_dump"):
        data = segment.model_dump()
    else:
        return True
    probability, silence = data.get("avg_logprob"), data.get("no_speech_prob")
    return (not isinstance(probability, (int, float)) or not isinstance(silence, (int, float))
            or not isfinite(probability) or not isfinite(silence) or probability < -1 or silence > 0.55)


async def transcribe_voice(voice: Voice, bot: Bot, settings: TelegramSettings, api: ApiCalls,
                           transcriber: GroqTranscriber, *, cancellation: TurnCancellation | None = None) -> Transcript:
    duration = voice.duration
    seconds = duration.total_seconds() if isinstance(duration, timedelta) else duration
    if not 0 < seconds <= settings.max_voice_seconds:
        raise BadVoice("Record a shorter voice note.")
    if voice.file_size == 0:
        raise BadVoice("The recording is empty. Send a new voice note or type the question.")
    if voice.file_size is not None and not 0 < voice.file_size <= settings.max_voice_bytes:
        raise BadVoice("The voice note is too large.")
    if voice.mime_type and voice.mime_type.split(";", 1)[0].strip().casefold() not in _VOICE_MIME_TYPES:
        raise BadVoice("Send a Telegram voice note in Ogg Opus, MP3 or M4A, or type the question.")
    buffer = bytearray()
    try:
        for lookup in range(2):
            if cancellation and cancellation.cancelled:
                return Transcript("", 0, 0, error="cancelled")
            try:
                available = await api.run(lambda: bot.get_file(voice.file_id), replay_safe=True, stage="get_file")
            except BadRequest:
                raise BadVoice("Telegram could not find this recording. Send a new voice note or type the question.") from None
            length = available.file_size if available.file_size is not None else voice.file_size
            if length is None or not 0 < length <= settings.max_voice_bytes:
                raise BadVoice("The voice note size is unavailable or exceeds the limit.")
            if isinstance(available, File) and not (available.file_path or "").startswith(f"{bot.base_file_url}/"):
                if lookup == 0:
                    continue
                break

            async def download() -> bytearray:
                buffer.clear()
                return await available.download_as_bytearray(buf=buffer)

            try:
                await api.run(download, replay_safe=True, stage="download_voice")
            except TelegramHTTPError as error:
                if error.status in {400, 404, 410}:
                    continue
                raise
            if cancellation and cancellation.cancelled:
                return Transcript("", 0, 0, error="cancelled")
            if len(buffer) > settings.max_voice_bytes:
                raise BadVoice("The downloaded recording exceeds the voice-note size limit.")
            _audio_type(buffer)
            return await asyncio.to_thread(transcriber.transcribe, bytes(buffer))
        raise BadVoice("Telegram no longer has a usable link for this recording. Send it again or type the question.")
    finally:
        buffer.clear()
