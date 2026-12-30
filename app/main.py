"""Command-line entry point.

With ``--enrich`` and domains, runs the whole pipeline and writes the company
profiles to ``output/output.json``, or to ``output/partial.json`` if one failed. Without
it, only crawls the domains and prints a JSON summary, or with ``--content`` the pages'
cleaned text. Without domains, only checks the configuration. Logs go to stderr.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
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
from app.schemas import CompanyProfile, CrawlResult, ProcessingStatus, SectionStatus
from app.urls import homepage_url
from app.utils import configure_logging, log_fields

logger = logging.getLogger(__name__)

OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT, METRICS = "output.json", "metrics.json"  # Of the last run in which nothing failed.
# Of a run that is not finished, or in which a company failed.
PARTIAL, PARTIAL_METRICS = "partial.json", "partial_metrics.json"
PREVIOUS = "previous_output.json"
PROFILES = TypeAdapter(list[CompanyProfile])

_Content = BaseModel | Sequence[BaseModel] | bytes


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
    ``output.json`` is only replaced at the end, and only if no company has failed.

    Raises:
        LlmError: If the LLM is not ready. This is found out before crawling.
        BrowserLaunchError: If the browser cannot be started.
    """

    finished: list[CompanyResult] = []
    saved = 0

    def save(result: CompanyResult) -> None:
        nonlocal saved
        finished.append(result)
        try:
            _write_files({OUTPUT_DIR / PARTIAL: [item.profile for item in finished]})
            saved = len(finished)
            (OUTPUT_DIR / PARTIAL_METRICS).unlink(missing_ok=True)  # Of an earlier run.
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
        logger.error("Interrupted. %d companies were finished", len(finished))
        _log_what_is_saved(saved)
        return 130
    metrics = summarise_run(
        [result.metrics for result in results],
        settings.llm_model,
        wall_seconds=time.perf_counter() - started,
    )
    is_complete = all(map(_is_complete, results))
    try:
        written = _write_results([result.profile for result in results], metrics, is_complete)
    except OSError as exc:  # For example because another program has the file open.
        logger.error("The results could not be written (%s)", type(exc).__name__)
        _log_what_is_saved(saved)
        return 1
    _print_overview(results, metrics, written)
    return 0 if is_complete else 1


def _log_what_is_saved(saved: int) -> None:
    """Say whether ``partial.json`` is of this run. One of an earlier run is not deleted."""
    path = OUTPUT_DIR / PARTIAL
    if saved:
        logger.error("The profiles of %d finished companies are in %s", saved, path)
    elif path.exists():
        logger.error("Nothing of this run was saved. %s is from an earlier run", path)
    else:
        logger.error("Nothing of this run was saved")


def _is_complete(result: CompanyResult) -> bool:
    """Tell whether a company was processed without a failure."""
    return result.metrics.extraction_succeeded and _has_every_section(result.profile)


def _has_every_section(profile: CompanyProfile) -> bool:
    """Tell whether every section could be worked on, even if some pages did not load."""
    sections = (
        profile.company_overview,
        profile.target_audience,
        profile.contact_points,
        profile.leadership,
    )
    return all(section.status is not SectionStatus.FAILED for section in sections)


def _write_results(
    profiles: list[CompanyProfile], metrics: RunMetrics, is_complete: bool
) -> Path:
    """Write both files, and return the path of the profiles.

    An incomplete run gets files of its own, so that it never replaces an earlier output.
    """
    path, metrics_path = OUTPUT_DIR / OUTPUT, OUTPUT_DIR / METRICS
    partial_path, partial_metrics_path = OUTPUT_DIR / PARTIAL, OUTPUT_DIR / PARTIAL_METRICS
    if not is_complete:
        _write_files({partial_path: profiles, partial_metrics_path: metrics})
        logger.error("A company failed, so %s was not written or changed", path)
        return partial_path
    files: dict[Path, _Content] = {path: profiles, metrics_path: metrics}
    previous = OUTPUT_DIR / PREVIOUS
    if _is_complete_output(path) or (
        _is_worth_keeping(path) and not _is_complete_output(previous)
    ):
        files = {previous: path.read_bytes(), **files}
    _write_files(files)
    for unneeded in (partial_path, partial_metrics_path):
        try:
            unneeded.unlink(missing_ok=True)
        except OSError:  # The results are written, which is what counts.
            logger.warning("%s is out of date, but could not be removed", unneeded)
    return path


def _is_complete_output(path: Path) -> bool:
    try:
        profiles = PROFILES.validate_json(path.read_bytes())
    except (FileNotFoundError, ValidationError):
        return False
    return bool(profiles) and all(map(_has_every_section, profiles))


def _is_worth_keeping(path: Path) -> bool:
    """Tell whether an earlier output has anything else than failed companies.

    A file that cannot be understood may come from another version, so it counts too. It
    never replaces a complete output that was kept before.
    """
    if not path.is_file():
        return False
    try:
        profiles = PROFILES.validate_json(path.read_bytes())
    except ValidationError:
        return True
    failed = ProcessingStatus.FAILED
    return any(profile.crawl_metadata.processing_status is not failed for profile in profiles)


def _write_files(files: Mapping[Path, _Content]) -> None:
    """Write files that belong together: all of them, or none.

    None is replaced before all are safely on the disk. If one cannot be replaced, for example
    because another program has it open, the others get their old content back.
    """
    prepared: list[tuple[Path, Path]] = []
    old: dict[Path, bytes | None] = {}
    try:
        for path, content in files.items():
            prepared.append((_prepare(path, _to_bytes(content)), path))
        for unfinished, path in prepared:
            before = path.read_bytes() if path.exists() else None
            unfinished.replace(path)
            old[path] = before
    except BaseException:  # Also if the user stops the program here.
        for path, before in old.items():
            _restore(path, before)
        raise
    finally:
        for unfinished, _ in prepared:
            with suppress(OSError):
                unfinished.unlink(missing_ok=True)


def _to_bytes(content: _Content) -> bytes:
    if isinstance(content, bytes):
        return content
    if isinstance(content, BaseModel):
        data = content.model_dump(mode="json")
    else:
        data = [item.model_dump(mode="json") for item in content]
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _restore(path: Path, data: bytes | None) -> None:
    try:
        if data is None:
            path.unlink(missing_ok=True)
        else:
            _prepare(path, data).replace(path)
    except OSError as exc:
        logger.error("%s could not be restored (%s)", path, type(exc).__name__)


def _prepare(path: Path, data: bytes) -> Path:
    """Write what a file will contain next to it, and return where."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    try:
        with unfinished.open("wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())  # Otherwise a power cut could leave an empty file.
    except OSError:
        with suppress(OSError):
            unfinished.unlink(missing_ok=True)
        raise
    return unfinished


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
