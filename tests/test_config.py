"""Tests for loading and validating settings."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import PROJECT_ROOT, Settings


def test_defaults() -> None:
    settings = Settings()

    assert settings.llm_provider == "ollama"
    assert settings.ollama_base_url.host == "localhost"
    assert settings.ollama_base_url.port == 11434
    assert settings.llm_model
    assert settings.max_concurrent_llm_requests == 1


def test_environment_overrides_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_MODEL=from-file\nMAX_PAGES_PER_DOMAIN=5\n", encoding="utf-8")
    monkeypatch.setenv("LLM_MODEL", "from-environment")

    settings = Settings(_env_file=env_file)

    assert settings.llm_model == "from-environment"
    assert settings.max_pages_per_domain == 5


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LLM_PROVIDER", "unknown"),
        ("OLLAMA_BASE_URL", "not-a-url"),
        ("LLM_MODEL", "   "),
        ("LLM_THINKING", "maybe"),
        ("LLM_TIMEOUT_SECONDS", "0"),
        ("LLM_MAX_ATTEMPTS", "0"),
        ("LLM_CONTEXT_TOKENS", "100"),
        ("LLM_MAX_OUTPUT_TOKENS", "0"),
        ("LLM_CONTENT_TOKENS", "0"),
        ("BROWSER_TIMEOUT_MS", "0"),
        ("NAVIGATION_TIMEOUT_MS", "0"),
        ("RENDER_WAIT_MS", "-1"),
        ("MAX_PAGE_ATTEMPTS", "0"),
        ("CRAWL_DELAY_MS", "-1"),
        ("MAX_HTML_CHARS", "0"),
        ("MAX_PAGE_TOKENS", "0"),
        ("MAX_COMPANY_TOKENS", "0"),
        ("MAX_PAGES_PER_DOMAIN", "0"),
        ("MAX_PAGES_PER_DOMAIN", "many"),
        ("MAX_CONCURRENT_DOMAINS", "0"),
        ("MAX_CONCURRENT_PAGES", "1000"),
        ("MAX_CONCURRENT_LLM_REQUESTS", "-1"),
        ("MAX_NAVIGATION_STEPS", "0"),
        ("MAX_NAVIGATION_SECONDS", "0"),
        ("MAX_SEARCHES_PER_COMPANY", "-1"),
        ("MAX_AUDIENCE_PAGES_PER_COMPANY", "21"),
        ("SEARCH_TIMEOUT_SECONDS", "0"),
        ("LOG_LEVEL", "LOUD"),
    ],
)
def test_invalid_value_is_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError) as exc_info:
        Settings()

    # pydantic-settings may report the field or the variable name.
    assert [str(error["loc"][0]).upper() for error in exc_info.value.errors()] == [name]


def test_blank_value_uses_default(monkeypatch: pytest.MonkeyPatch) -> None:
    default = Settings().max_pages_per_domain
    monkeypatch.setenv("MAX_PAGES_PER_DOMAIN", "")

    assert Settings().max_pages_per_domain == default


def test_misspelled_key_in_env_file_is_rejected(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("MAX_PAGE_PER_DOMAIN=5\n", encoding="utf-8")

    with pytest.raises(ValidationError):
        Settings(_env_file=env_file)


def test_settings_are_read_only() -> None:
    settings = Settings()

    with pytest.raises(ValidationError):
        settings.llm_model = "other"


def test_env_example_lists_every_setting_with_its_default() -> None:
    example = PROJECT_ROOT / ".env.example"
    keys = {
        line.split("=", 1)[0]
        for line in example.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    }

    assert keys == {name.upper() for name in Settings.model_fields}
    assert Settings(_env_file=example) == Settings()


def test_answer_must_leave_room_for_a_prompt() -> None:
    assert Settings(llm_context_tokens=4096, llm_max_output_tokens=2096)
    with pytest.raises(ValidationError, match="LLM_CONTEXT_TOKENS must be at least 2000 larger"):
        Settings(llm_context_tokens=4096, llm_max_output_tokens=2097)


@pytest.mark.parametrize("value", ["", "   ", None])
def test_search_key_is_optional(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is not None:
        monkeypatch.setenv("SERPAPI_API_KEY", value)

    assert not Settings().serpapi_api_key


def test_search_key_is_never_shown(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SERPAPI_API_KEY", " secret-key ")
    settings = Settings()

    assert settings.serpapi_api_key is not None
    assert settings.serpapi_api_key.get_secret_value() == "secret-key"
    assert "secret-key" not in f"{settings} {settings!r} {settings.model_dump_json()}"

    env_file = tmp_path / ".env"
    env_file.write_text("SERPAPI_KEY=secret-key\n", encoding="utf-8")  # The name is misspelled.
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=env_file)
    assert "serpapi_key" in str(caught.value).lower()
    assert "secret-key" not in str(caught.value)
