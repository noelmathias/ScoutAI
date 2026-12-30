"""Application configuration.

Values come from environment variables first, then the project's ``.env`` file,
then the defaults below. Create one ``Settings`` at startup and pass it to the
components that need it.
"""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, HttpUrl, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MIN_PROMPT_TOKENS = 2_000  # Room for the instructions and some content.


class Settings(BaseSettings):
    """Validated, read-only runtime settings.

    Each field maps to the environment variable of the same name in upper case,
    for example ``llm_model`` to ``LLM_MODEL``. Unknown keys in ``.env`` are
    rejected so that a misspelled name fails at startup.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        hide_input_in_errors=True,  # A misspelled key name must not print the key.
    )

    llm_provider: Literal["ollama"] = "ollama"
    ollama_base_url: HttpUrl = HttpUrl("http://localhost:11434")
    llm_model: str = Field(default="qwen3.5:4b", min_length=1)
    llm_thinking: bool = Field(
        default=False,
        description="Let models that can think do so before answering. Slow, and it uses "
        "up the output budget.",
    )
    llm_timeout_seconds: int = Field(
        default=900, ge=10, le=7_200, description="Limit for one answer of the LLM."
    )
    llm_max_attempts: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Answers requested per company, counting the first, until one is usable.",
    )
    llm_context_tokens: int = Field(
        default=8_192,
        ge=2_560,
        le=262_144,
        description="Context window: instructions, content and answer together.",
    )
    llm_max_output_tokens: int = Field(
        default=1_500, ge=256, le=32_768, description="Reserved for the answer."
    )
    llm_content_tokens: int = Field(
        default=4_500,
        ge=500,
        le=100_000,
        description="Estimated tokens of page text sent per company.",
    )

    navigation_timeout_ms: int = Field(
        default=30_000,
        ge=1_000,
        le=120_000,
        description="Limit for a page to respond and load its document.",
    )
    browser_timeout_ms: int = Field(
        default=30_000,
        ge=1_000,
        le=120_000,
        description="Limit for every other browser operation, such as reading a page.",
    )
    render_wait_ms: int = Field(
        default=3_000,
        ge=0,
        le=30_000,
        description="Longest wait for scripts to finish rendering a loaded page.",
    )
    render_retry_ms: int = Field(
        default=5_000,
        ge=0,
        le=30_000,
        description="Further wait, once per page, if its main content is still missing.",
    )

    max_pages_per_domain: int = Field(default=8, ge=1, le=50)
    max_page_attempts: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Attempts per page, counting the first, for transient failures.",
    )
    crawl_delay_ms: int = Field(
        default=1_000,
        ge=0,
        le=60_000,
        description="Minimum time between page loads on one domain.",
    )

    max_navigation_steps: int = Field(
        default=60,
        ge=1,
        le=200,
        description="Decisions of the planner per company: a search, or pages loaded together.",
    )
    max_navigation_seconds: int = Field(
        default=300,
        ge=10,
        le=3_600,
        description="No new step begins after this time. One that has begun is finished.",
    )

    serpapi_api_key: SecretStr | None = Field(
        default=None,
        description="Turns on Google searches through SerpApi. Without it, only the "
        "companies' websites are used.",
    )
    max_searches_per_company: int = Field(default=5, ge=0, le=20)
    max_search_pages_per_company: int = Field(
        default=3, ge=0, le=20, description="Pages found by a search, besides those above."
    )
    max_audience_pages_per_company: int = Field(
        default=8,
        ge=0,
        le=20,
        description="Pages for one group of customers each, besides those above.",
    )
    search_timeout_seconds: int = Field(
        default=20, ge=1, le=120, description="Limit for one attempt at a search."
    )

    max_html_chars: int = Field(
        default=10_000_000,
        ge=10_000,
        le=100_000_000,
        description="HTML beyond this length is not read.",
    )
    max_page_tokens: int = Field(
        default=1_500, ge=500, le=20_000, description="Estimated tokens kept per page."
    )
    max_company_tokens: int = Field(
        default=6_000, ge=1_000, le=100_000, description="Estimated tokens kept per company."
    )

    max_concurrent_domains: int = Field(default=2, ge=1, le=10)
    max_concurrent_pages: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Browser pages open at once, across all domains.",
    )
    max_concurrent_llm_requests: int = Field(default=1, ge=1, le=8)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @model_validator(mode="after")
    def _context_has_room_for_a_prompt(self) -> Self:
        if self.llm_context_tokens - self.llm_max_output_tokens < MIN_PROMPT_TOKENS:
            raise ValueError(
                "LLM_CONTEXT_TOKENS must be at least "
                f"{MIN_PROMPT_TOKENS} larger than LLM_MAX_OUTPUT_TOKENS"
            )
        return self
