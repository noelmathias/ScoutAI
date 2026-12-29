"""Tests for the Ollama client, with a fake server."""

import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from app import llm
from app.config import Settings
from app.llm import (
    ContextLengthError,
    LlmError,
    LlmReply,
    LlmResponseError,
    LlmTimeoutError,
    LlmUnavailableError,
    ModelNotFoundError,
    OllamaClient,
)

Handler = Callable[[httpx.Request], httpx.Response]
SHOW = {"capabilities": ["completion"], "model_info": {"qwen2.context_length": 32_768}}
SHOW_THINKING = SHOW | {"capabilities": ["completion", "thinking"]}
CHAT = {
    "message": {"role": "assistant", "content": '{"a": 1}'},
    "done_reason": "stop",
    "prompt_eval_count": 1200,
    "eval_count": 80,
    "load_duration": 2_000_000_000,
    "prompt_eval_duration": 20_000_000_000,
    "eval_duration": 8_000_000_000,
    "total_duration": 30_500_000_000,
}
MESSAGES = [{"role": "user", "content": "Hello"}]


@pytest.fixture(autouse=True)
def no_pauses(monkeypatch: pytest.MonkeyPatch) -> None:
    async def sleep(_: float) -> None:
        pass

    monkeypatch.setattr(llm.asyncio, "sleep", sleep)


def server(show: Any = SHOW, chat: Any = CHAT, requests: list[Any] | None = None) -> Handler:
    """Return a server that gives fixed replies. Exceptions are raised instead."""

    def handle(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append((request.url.path, json.loads(request.content)))
        reply = show if request.url.path == "/api/show" else chat
        if isinstance(reply, list):
            reply = reply.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    return handle


def ask(handler: Handler, check: bool = True, **settings: Any) -> LlmReply:
    async def run() -> LlmReply:
        transport = httpx.MockTransport(handler)
        async with OllamaClient(Settings(**settings), transport) as client:
            if check:
                await client.check()
            return await client.ask(MESSAGES, {"type": "object"})

    return asyncio.run(run())


def error(status: int, message: str) -> httpx.Response:
    return httpx.Response(status, json={"error": message})


# --- Requests ----------------------------------------------------------------


def test_request_is_deterministic_structured_and_bounded() -> None:
    requests: list[Any] = []

    ask(
        server(requests=requests),
        llm_model="some:1b",
        llm_context_tokens=4096,
        llm_max_output_tokens=512,
    )

    [_, (path, body)] = requests
    assert path == "/api/chat"
    assert body["model"] == "some:1b"
    assert body["messages"] == MESSAGES
    assert body["format"] == {"type": "object"}
    assert body["stream"] is False
    assert body["truncate"] is False
    assert body["options"] == {
        "temperature": 0,
        "seed": 0,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "repeat_penalty": 1,
        "num_ctx": 4096,
        "num_predict": 512,
    }


@pytest.mark.parametrize(
    ("show", "setting", "sent"),
    [
        (SHOW_THINKING, False, False),  # Must be switched off, or it thinks by default.
        (SHOW_THINKING, True, True),
        (SHOW, False, None),
        (SHOW, True, None),  # The server would reject the request.
    ],
)
def test_thinking_is_only_mentioned_to_models_that_can(
    show: dict[str, Any], setting: bool, sent: bool | None
) -> None:
    requests: list[Any] = []

    ask(server(show, requests=requests), llm_thinking=setting)

    assert requests[-1][1].get("think") is sent


def test_unsupported_thinking_is_reported(caplog: pytest.LogCaptureFixture) -> None:
    ask(server(), llm_thinking=True)

    assert "llm_cannot_think" in caplog.text


def test_reply_has_content_and_measurements() -> None:
    reply = ask(server())

    assert reply.content == '{"a": 1}'
    assert reply.is_complete
    assert (reply.usage.prompt_tokens, reply.usage.completion_tokens) == (1200, 80)
    assert reply.usage.load_seconds == 2
    assert reply.usage.prompt_seconds == 20
    assert reply.usage.generation_seconds == 8
    assert reply.usage.total_seconds == 30.5


def test_answer_cut_off_at_the_limit_is_marked() -> None:
    assert not ask(server(chat=CHAT | {"done_reason": "length"})).is_complete


def test_number_of_simultaneous_requests_is_limited() -> None:
    running = most = 0

    async def handle(request: httpx.Request) -> httpx.Response:
        nonlocal running, most
        running += 1
        most = max(most, running)
        for _ in range(5):
            await asyncio.to_thread(lambda: None)  # Lets the other requests start.
        running -= 1
        return httpx.Response(200, json=CHAT)

    async def run() -> None:
        settings = Settings(max_concurrent_llm_requests=2)
        async with OllamaClient(settings, httpx.MockTransport(handle)) as client:
            await asyncio.gather(*(client.ask(MESSAGES, {}) for _ in range(6)))

    asyncio.run(run())
    assert most == 2


# --- Failures ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("chat", "expected", "message"),
    [
        (httpx.ConnectError("refused"), LlmUnavailableError, "ollama serve"),
        (httpx.ConnectTimeout("slow"), LlmUnavailableError, "in time"),
        (httpx.ReadTimeout("slow"), LlmTimeoutError, "in time"),
        (httpx.RemoteProtocolError("closed"), LlmUnavailableError, "interrupted"),
        (error(500, "out of memory"), LlmUnavailableError, "HTTP 500"),
        (error(404, "model 'x' not found"), ModelNotFoundError, "ollama pull"),
        (error(400, "request exceeds the available context size"), ContextLengthError, "fit"),
        (error(400, "invalid format"), LlmResponseError, "HTTP 400"),
        (httpx.Response(200, text="<html>"), LlmResponseError, "unexpected reply"),
        (httpx.Response(200, json={"done": True}), LlmResponseError, "unexpected reply"),
        (CHAT | {"eval_count": "many"}, LlmResponseError, "unexpected reply"),
    ],
)
def test_failures_become_clear_errors(chat: Any, expected: type[LlmError], message: str) -> None:
    replies = chat if isinstance(chat, dict | httpx.Response) else [chat, chat]

    with pytest.raises(expected, match=message):
        ask(server(chat=replies))


@pytest.mark.parametrize("failure", [httpx.ConnectError("refused"), error(503, "busy")])
def test_temporary_failure_is_retried_once(failure: Any) -> None:
    assert ask(server(chat=[failure, CHAT])).content


@pytest.mark.parametrize("failure", [httpx.ReadTimeout("slow"), error(400, "invalid")])
def test_lasting_failure_is_not_retried(failure: Any) -> None:
    requests: list[Any] = []

    with pytest.raises(LlmError):
        ask(server(chat=[failure, CHAT], requests=requests), check=False)

    assert len(requests) == 1


def test_server_details_are_logged_but_not_part_of_the_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = r"open C:\Users\jane\.ollama\models\blob: failed"

    with caplog.at_level(logging.WARNING), pytest.raises(LlmError) as caught:
        ask(server(chat=[error(500, secret), error(500, secret)]), check=False)

    assert "jane" not in str(caught.value)
    assert "blob" in caplog.text


def test_page_text_is_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger="app"):
        ask(server())

    assert "Hello" not in caplog.text


# --- Checking the server -----------------------------------------------------


def test_missing_model_is_found_before_any_work() -> None:
    with pytest.raises(ModelNotFoundError, match="ollama pull nope:1b"):
        ask(server(show=error(404, "model 'nope:1b' not found")), llm_model="nope:1b")


def test_context_larger_than_the_model_supports_is_rejected() -> None:
    with pytest.raises(ContextLengthError, match="supports only 32768"):
        ask(server(), llm_context_tokens=40_000)


def test_unknown_model_details_are_no_problem() -> None:
    assert ask(server(show={})).content


def test_configured_proxies_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.test:8080")

    client = OllamaClient(Settings())

    assert not client._http._mounts
