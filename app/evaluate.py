"""Command-line entry point of the evaluation.

Compares finished company profiles with the gold dataset, prints a summary, and writes
all results to a report. This needs no network and no LLM, and never changes a profile.

    python -m app.evaluate --predictions output/output.json --gold evaluation/gold_dataset.json
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from app.config import PROJECT_ROOT
from app.evaluation.dataset import EVALUATION_DIR, BenchmarkError, load_dataset
from app.evaluation.predictions import load_profiles, load_rejected_claims
from app.evaluation.report import EvaluationReport, evaluate
from app.evaluation.sources import Sources, unproven_facts
from app.evaluation.summary import render


def main(argv: Sequence[str] = ()) -> int:
    """Run the command line and return a process exit code.

    0 means that the evaluation was done, whatever the scores are. 2 means that an input
    is missing or invalid; nothing is written then.
    """
    parser = argparse.ArgumentParser(
        prog="python -m app.evaluate",
        description="Measure company profiles against verified facts.",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=PROJECT_ROOT / "output" / "output.json",
        help="the profiles (default: output/output.json)",
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=EVALUATION_DIR / "gold_dataset.json",
        help="the verified facts (default: evaluation/gold_dataset.json)",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=EVALUATION_DIR / "sources",
        help="folder of the quotations found on the pages (default: evaluation/sources)",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        help="metrics.json of the same run, to report the claims that it rejected",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=EVALUATION_DIR / "report.json",
        help="where to write the results (default: evaluation/report.json)",
    )
    args = parser.parse_args(argv)
    try:
        dataset = load_dataset(args.gold)
        profiles = load_profiles(args.predictions)
        sources = Sources.load(args.sources)
        rejected = load_rejected_claims(args.metrics, profiles) if args.metrics else None
        if unproven := unproven_facts(dataset, sources):
            raise BenchmarkError("these facts are not proven:\n  " + "\n  ".join(unproven))
    except BenchmarkError as exc:
        _print(f"Invalid input: {exc}", sys.stderr)
        return 2
    report = evaluate(dataset, profiles, sources, rejected)
    try:
        _write(args.report, report)
    except OSError as exc:
        _print(f"The report cannot be written: {exc.strerror}", sys.stderr)
        return 2
    _print(f"{render(report)}\n\nEvery single result is in {args.report}", sys.stdout)
    return 0


def _write(path: Path, report: EvaluationReport) -> None:
    text = json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def _print(text: str, stream: TextIO) -> None:
    """Print even characters that the console's encoding does not have."""
    encoding = stream.encoding or "utf-8"
    print(text.encode(encoding, "replace").decode(encoding), file=stream)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
