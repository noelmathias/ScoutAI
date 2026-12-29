"""LLM access: sending prompts to a local Ollama server.

Everything that is specific to Ollama is in this module. It uses the native
``/api/chat`` endpoint, which unlike the OpenAI-compatible one reports timings
and lets the context size be set per request.

Errors carry a short message that is safe to show. What the server said goes to
the log only, because it may contain local file paths.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Self

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.utils import log_fields, retry_while

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_SECONDS = 5
CHECK_TIMEOUT_SECONDS = 30
CONNECTION_ATTEMPTS = 2
MAX_SERVER_MESSAGE_CHARS = 300

# The same prompt should give the same answer. The penalties are reset because some
# models, including the default one, ship with a high presence penalty. That makes
# them avoid words they have already seen, which works against exact quotations.
DETERMINISTIC_OPTIONS = {
    "temperature": 0,
    "seed": 0,
    "presence_penalty": 0,
    "frequency_penalty": 0,
    "repeat_penalty": 1,
}


class LlmError(Exception):
    """The LLM gave no usable answer. The message is safe to show to users."""


class LlmUnavailableError(LlmError):
    """The server cannot be reached, or failed."""


class ModelNotFoundError(LlmError):
    """The configured model is not installed."""


class LlmTimeoutError(LlmError):
    """The answer took too long."""


class ContextLengthError(LlmError):
    """The prompt does not fit the context window."""


class LlmResponseError(LlmError):
    """The server's reply was not in the expected form."""


@dataclass(frozen=True, slots=True)
class LlmUsage:
    """What one answer took, as measured by the server."""

    prompt_tokens: int
    completion_tokens: int
    load_seconds: float
    prompt_seconds: float
    generation_seconds: float
    total_seconds: float


@dataclass(frozen=True, slots=True)
class LlmReply:
    content: str
    is_complete: bool  # False if the answer was cut off at the output limit.
    usage: LlmUsage


class _Message(BaseModel):
    content: str


class _ChatResponse(BaseModel):
    """The parts used of a ``/api/chat`` response. Durations are in nanoseconds."""

    message: _Message
    done_reason: str | None = None
    prompt_eval_count: int = Field(default=0, ge=0)
    eval_count: int = Field(default=0, ge=0)
    load_duration: int = Field(default=0, ge=0)
    prompt_eval_duration: int = Field(default=0, ge=0)
    eval_duration: int = Field(default=0, ge=0)
    total_duration: int = Field(default=0, ge=0)

    def usage(self) -> LlmUsage:
        return LlmUsage(
            prompt_tokens=self.prompt_eval_count,
            completion_tokens=self.eval_count,
            load_seconds=self.load_duration / 1e9,
            prompt_seconds=self.prompt_eval_duration / 1e9,
            generation_seconds=self.eval_duration / 1e9,
            total_seconds=self.total_duration / 1e9,
        )


class _ModelInfo(BaseModel):
    """The parts used of a ``/api/show`` response."""

    capabilities: list[str] = []
    model_info: dict[str, Any] = {}

    @property
    def context_length(self) -> int | None:
        for key, value in self.model_info.items():
            if key.endswith(".context_length") and isinstance(value, int):
                return value
        return None


class OllamaClient:
    """Asks one model for structured answers. Use as an async context manager.

    Call ``check`` first. It finds out whether the model can think, which decides
    how requests must be written.
    """

    def __init__(
        self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._settings = settings
        self._can_think = False
        self._limit = asyncio.Semaphore(settings.max_concurrent_llm_requests)
        self._http = httpx.AsyncClient(
            base_url=str(settings.ollama_base_url),
            timeout=httpx.Timeout(
                settings.llm_timeout_seconds, connect=CONNECT_TIMEOUT_SECONDS, pool=None
            ),
            transport=transport,
            trust_env=False,  # Page content must not pass through a configured proxy.
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self._http.aclose()

    async def check(self) -> None:
        """Make sure that the server is running and the model fits the settings.

        Raises:
            LlmError: With an explanation of what to change.
        """
        model = self._settings.llm_model
        response = await self._post("/api/show", {"model": model}, timeout=CHECK_TIMEOUT_SECONDS)
        try:
            info = _ModelInfo.model_validate_json(response.content)
        except ValidationError as exc:
            raise LlmResponseError("The Ollama server gave an unexpected reply") from exc

        wanted = self._settings.llm_context_tokens
        if info.context_length and wanted > info.context_length:
            raise ContextLengthError(
                f"LLM_CONTEXT_TOKENS is {wanted}, but {model} supports only {info.context_length}"
            )
        self._can_think = "thinking" in info.capabilities
        if self._settings.llm_thinking and not self._can_think:
            logger.warning(log_fields("llm_cannot_think", model=model))
        logger.info(log_fields("llm_ready", model=model, can_think=self._can_think))

    async def ask(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> LlmReply:
        """Return the model's answer, which the server forces into a JSON schema.

        A complete answer matches the schema's structure. Its content is not checked.

        Raises:
            LlmError: If there is no answer at all.
        """
        settings = self._settings
        request: dict[str, Any] = {
            "model": settings.llm_model,
            "messages": messages,
            "format": schema,
            "stream": False,
            "truncate": False,  # Otherwise the start of a long prompt is silently dropped.
            "options": {
                **DETERMINISTIC_OPTIONS,
                "num_ctx": settings.llm_context_tokens,
                "num_predict": settings.llm_max_output_tokens,
            },
        }
        # Models that can think do so unless told not to, and use up the output limit
        # before answering. Other models reject the setting.
        if self._can_think:
            request["think"] = settings.llm_thinking

        async with self._limit:
            response = await self._post("/api/chat", request)
        try:
            chat = _ChatResponse.model_validate_json(response.content)
        except ValidationError as exc:
            raise LlmResponseError("The Ollama server gave an unexpected reply") from exc
        return LlmReply(
            content=chat.message.content,
            is_complete=chat.done_reason != "length",
            usage=chat.usage(),
        )

    async def _post(
        self, path: str, body: dict[str, Any], timeout: float | None = None
    ) -> httpx.Response:
        """Send a request, once more if the connection or the server failed."""
        options = {} if timeout is None else {"timeout": timeout}

        async def send() -> httpx.Response | LlmUnavailableError:
            try:
                response = await self._http.post(path, json=body, **options)
            except httpx.ConnectError as exc:
                logger.warning(log_fields("llm_unreachable", error=type(exc).__name__))
                return LlmUnavailableError("Ollama is not reachable; start it with `ollama serve`")
            except httpx.TimeoutException as exc:
                if isinstance(exc, httpx.ConnectTimeout):
                    return LlmUnavailableError("Ollama did not accept the connection in time")
                raise LlmTimeoutError("The LLM did not answer in time") from exc
            except httpx.HTTPError as exc:
                logger.warning(log_fields("llm_connection_failed", error=type(exc).__name__))
                return LlmUnavailableError("The connection to Ollama was interrupted")
            if response.status_code >= 500:
                logger.warning(self._describe(response))
                return LlmUnavailableError(f"Ollama failed with HTTP {response.status_code}")
            return response

        def failed(result: httpx.Response | LlmUnavailableError) -> bool:
            return isinstance(result, LlmUnavailableError)

        result = await retry_while(failed, CONNECTION_ATTEMPTS, asyncio.sleep)(send)
        if isinstance(result, LlmUnavailableError):
            raise result
        if result.is_success:
            return result

        logger.error(self._describe(result))
        message = _server_message(result).lower()
        if result.status_code == 404 and "model" in message:
            model = self._settings.llm_model
            raise ModelNotFoundError(
                f"The model {model} is not installed; run `ollama pull {model}`"
            )
        if "context" in message and ("exceed" in message or "length" in message):
            raise ContextLengthError("The prompt does not fit LLM_CONTEXT_TOKENS")
        raise LlmResponseError(f"Ollama rejected the request with HTTP {result.status_code}")

    @staticmethod
    def _describe(response: httpx.Response) -> str:
        return log_fields(
            "llm_http_error", status=response.status_code, message=_server_message(response)
        )


def _server_message(response: httpx.Response) -> str:
    try:
        message = response.json()["error"]
    except (ValueError, KeyError, TypeError):
        message = response.text
    return str(message)[:MAX_SERVER_MESSAGE_CHARS]
