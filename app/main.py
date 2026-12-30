"""Command-line entry point.

With ``--enrich`` and domains, runs the whole pipeline and writes the company
profiles to ``output/output.json``. Without it, only crawls the domains and prints
a JSON summary, or with ``--content`` the pages' cleaned text. Without domains, only
checks the configuration. Logs go to stderr.
"""

import argparse
import asyncio
import json
import logging
import shutil
import sys
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from pydantic import BaseModel, TypeAdapter, ValidationError

from app.browser import BrowserLaunchError
from app.config import PROJECT_ROOT, Settings
from app.content_extractor import prepare_company
from app.crawler import crawl_and_process, crawl_domains, failed_document
from app.enricher import CompanyResult, enrich_companies
from app.llm import LlmError, OllamaClient
from app.metrics import RunMetrics, summarise_run
from app.schemas import CompanyProfile, CrawlResult, ProcessingStatus
from app.urls import homepage_url
from app.utils import configure_logging, log_fields

logger = logging.getLogger(__name__)

OUTPUT_DIR = PROJECT_ROOT / "output"
PARTIAL = "partial.json"  # The companies finished so far. Removed once all are written.
PROFILES = TypeAdapter(list[CompanyProfile])


def main(argv: Sequence[str] = ()) -> int:
    """Run the command line and return a process exit code.

    0 means success, 1 that a company could not be processed or a required program
    is not available, 2 that the arguments or the configuration are invalid, and 130 that
    the run was interrupted.
    """
    parser = argparse.ArgumentParser(
        prog="python -m app.main", description="Collect facts about companies from their websites."
    )
    parser.add_argument("domains", nargs="*", metavar="DOMAIN", help="such as postman.com")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--enrich",
        action="store_true",
        help="extract company profiles with the LLM and write them to output/output.json",
    )
    modes.add_argument(
        "--content", action="store_true", help="print the pages' cleaned text for the LLM"
    )
    args = parser.parse_args(argv)
    if args.enrich and not args.domains:
        print("Invalid argument: --enrich needs at least one domain", file=sys.stderr)
        return 2
    try:
        homepages = [homepage_url(domain) for domain in args.domains]
    except ValueError as exc:
        print(f"Invalid argument: {exc}", file=sys.stderr)
        return 2
    try:
        settings = Settings()
    except ValidationError as exc:
        print(f"Invalid configuration:\n{exc}", file=sys.stderr)
        return 2

    configure_logging(settings.log_level)
    logger.info(
        "Configuration loaded: provider=%s model=%s base_url=%s",
        settings.llm_provider,
        settings.llm_model,
        f"{settings.ollama_base_url.host}:{settings.ollama_base_url.port}",  # No credentials.
    )
    logger.info(
        "Limits: timeout=%dms pages_per_domain=%d domains=%d pages=%d llm_requests=%d searches=%d",
        settings.browser_timeout_ms,
        settings.max_pages_per_domain,
        settings.max_concurrent_domains,
        settings.max_concurrent_pages,
        settings.max_concurrent_llm_requests,
        settings.max_searches_per_company if settings.serpapi_api_key else 0,
    )
    if not homepages:
        logger.info("No domains given, so there is nothing to crawl.")
        return 0

    try:
        if args.enrich:
            return _enrich(homepages, settings)
        if args.content:
            prepare = partial(prepare_company, settings=settings)
            documents = asyncio.run(
                crawl_and_process(homepages, settings, prepare, failed_document)
            )
            output = [document.model_dump(mode="json") for document in documents]
            crawls = [document.crawl_metadata for document in documents]
        else:
            results = asyncio.run(crawl_domains(homepages, settings))
            output = [_summary(result) for result in results]
            crawls = [result.metadata() for result in results]
    except BrowserLaunchError as exc:
        logger.error("The browser could not be started: %s", exc)
        return 1
    except LlmError as exc:
        logger.error("The LLM is not ready: %s", exc)
        return 1
    print(json.dumps(output, indent=2))
    return 1 if any(c.processing_status is ProcessingStatus.FAILED for c in crawls) else 0


def _enrich(homepages: list[str], settings: Settings) -> int:
    """Run the whole pipeline, write its results and return the exit code.

    Every finished company is saved at once, so that little is lost if the run is stopped.

    Raises:
        LlmError: If the LLM is not ready. This is found out before crawling.
        BrowserLaunchError: If the browser cannot be started.
    """

    finished: list[CompanyResult] = []

    def save(result: CompanyResult) -> None:
        finished.append(result)
        try:
            _write_json(OUTPUT_DIR / PARTIAL, [item.profile for item in finished])
        except OSError as exc:  # The final files are what counts.
            logger.warning(log_fields("partial_not_saved", error=type(exc).__name__))

    async def run() -> list[CompanyResult]:
        async with OllamaClient(settings) as client:
            await client.check()
            # The browser is closed before the LLM starts, because both need much memory.
            prepare = partial(prepare_company, settings=settings)
            documents = await crawl_and_process(homepages, settings, prepare, failed_document)
            return await enrich_companies(documents, client, settings, save)

    started = time.perf_counter()
    try:
        results = asyncio.run(run())
    except KeyboardInterrupt:
        saved = f"in {OUTPUT_DIR / PARTIAL}" if finished else "so nothing was written"
        logger.error("Interrupted. %d companies were finished, %s", len(finished), saved)
        return 130
    metrics = summarise_run(
        [result.metrics for result in results],
        settings.llm_model,
        wall_seconds=time.perf_counter() - started,
    )
    try:
        written = _write_results([result.profile for result in results], metrics)
    except OSError as exc:  # For example because another program has the file open.
        logger.error("The results could not be written (%s)", type(exc).__name__)
        logger.error("The profiles are in %s", OUTPUT_DIR / PARTIAL)
        return 1
    _print_overview(results, metrics, written)
    return 0 if all(result.metrics.extraction_succeeded for result in results) else 1


def _write_results(profiles: list[CompanyProfile], metrics: RunMetrics) -> Path:
    """Write both files, and return the path of the profiles.

    If no company could be processed, for example without internet access, an earlier output
    that is of use stays. Otherwise it is kept as ``previous_output.json``.
    """
    path, metrics_path = OUTPUT_DIR / "output.json", OUTPUT_DIR / "metrics.json"
    if _is_useful(path):
        if all(_has_failed(profile) for profile in profiles):
            logger.error("No company could be processed, so %s stays as it was", path)
            path, metrics_path = OUTPUT_DIR / "failed.json", OUTPUT_DIR / "failed_metrics.json"
        else:
            shutil.copyfile(path, OUTPUT_DIR / "previous_output.json")
    _write_json(path, profiles)
    _write_json(metrics_path, metrics)
    (OUTPUT_DIR / PARTIAL).unlink(missing_ok=True)
    return path


def _is_useful(path: Path) -> bool:
    """Tell whether a file has the profile of at least one company that did not fail."""
    try:
        profiles = PROFILES.validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return False
    return not all(_has_failed(profile) for profile in profiles)


def _has_failed(profile: CompanyProfile) -> bool:
    return profile.crawl_metadata.processing_status is ProcessingStatus.FAILED


def _write_json(path: Path, content: BaseModel | Sequence[BaseModel]) -> None:
    """Write a file completely or not at all, so that a crash leaves the old one."""
    if isinstance(content, BaseModel):
        data = content.model_dump(mode="json")
    else:
        data = [item.model_dump(mode="json") for item in content]
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    unfinished.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    unfinished.replace(path)


def _print_overview(
    results: Sequence[CompanyResult], metrics: RunMetrics, written: Path
) -> None:
    for result in results:
        profile, claims = result.profile, result.metrics.claims
        print(
            f"{profile.website_url}  {profile.crawl_metadata.processing_status}"
            f"  confidence {profile.confidence_score:.2f}"
            f"  audience {len(profile.target_audience.data)}"
            f"  contacts {len(profile.contact_points.data)}"
            f"  leaders {len(profile.leadership.data)}"
            f"  claims {claims.supported}/{claims.claims}"
        )
    llm = metrics.totals.llm
    print(
        f"{metrics.llm_model}: {llm.prompt_tokens} prompt and {llm.completion_tokens} completion "
        f"tokens, {llm.total_seconds:.0f} s of {metrics.wall_seconds:.0f} s in the LLM"
    )
    print(f"Written to {written}, with the metrics next to it")


def _summary(result: CrawlResult) -> dict[str, object]:
    """Return the result as JSON-ready data, without the pages' HTML."""
    return {
        **result.model_dump(mode="json", exclude={"pages": {"__all__": {"html"}}}),
        "crawl_metadata": result.metadata().model_dump(mode="json"),
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
