"""Command-line entry point of the evaluation.

Compares finished company profiles with the gold dataset, and prints a summary. All results
are only written to a file if ``--report`` names one. This needs no network and no LLM, and
never changes a profile.

    python -m app.evaluate --metrics evaluation/sample_metrics.json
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

UNPROVEN_METRICS = (
    "The metrics have no fingerprint of the predictions, so it is not established that they "
    "belong together. The numbers of rejected claims fit the rates in the profiles, but could "
    "be those of a similar run."
)
UNVERIFIED_COUNTS = (
    "The metrics name these predictions with a matching fingerprint. It does not cover the "
    "numbers of rejected claims, so their origin is not verified."
)


def main(argv: Sequence[str] = ()) -> int:
    """Run the command line and return a process exit code.

    0 means that the evaluation was done, whatever the scores are. 2 means that an input
    is missing or invalid; nothing is written then. Without ``--report``, nothing is ever
    written.
    """
    parser = argparse.ArgumentParser(
        prog="python -m app.evaluate",
        description="Measure company profiles against reference facts.",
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
        help="the reference facts (default: evaluation/gold_dataset.json)",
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
        help="metrics.json of the same run; without it, the number of rejected claims is unknown",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="write every single result to this file (default: only print the summary)",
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
    notes = []
    if rejected:
        notes.append(UNVERIFIED_COUNTS if rejected.names_predictions else UNPROVEN_METRICS)
    report = evaluate(dataset, profiles, sources, rejected.counts if rejected else None, notes)
    if args.report:
        try:
            _write(args.report, report)
        except OSError as exc:
            _print(f"The report cannot be written: {exc.strerror}", sys.stderr)
            return 2
        ending = f"Every single result is in {args.report}"
    else:
        ending = "No report was written. Use --report to save every single result."
    _print(f"{render(report)}\n\n{ending}", sys.stdout)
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
