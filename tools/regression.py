"""Runs the analysis over a corpus of real file pairs and checks each
verdict against the one recorded for it. Meant to be run by hand before and
after touching thresholds or the correlation; it needs the real media, so it
is not part of the test suite or CI.

    python tools/regression.py [manifest.json]

The manifest defaults to tools/regression_cases.json (not versioned: it
holds paths on your machine). See tools/regression_cases.example.json.
"""
import asyncio
import json
import sys
import time
from pathlib import Path

from delay_check.api import analyze, Verdict
from delay_check.commons import set_console_output
from delay_check.utils import (
    initialize, check_file, FileValidationError, AudioProcessingError
)


DEFAULT_MANIFEST = Path(__file__).parent / "regression_cases.json"
DEFAULT_TOLERANCE_MS = 20
DEFAULT_STEP_TOLERANCE_MS = 40
DRIFT_PERCENT_REL_TOLERANCE = 0.05


def run_case(case: dict) -> tuple[str, str]:
    """Returns (status, detail), status being PASS, FAIL, SKIP or ERROR."""
    reference, dubbed = Path(case["reference"]), Path(case["dubbed"])
    missing = [str(path) for path in (reference, dubbed) if not path.is_file()]
    if missing:
        return "SKIP", f"file not found: {', '.join(missing)}"

    try:
        ref_info = check_file(reference, "reference", case.get("reference_track", 1))
        dub_info = check_file(dubbed, "dubbed", case.get("dubbed_track", 1))
        result = asyncio.run(analyze(ref_info, dub_info))
    except (FileValidationError, AudioProcessingError) as e:
        return "ERROR", str(e)

    expected = Verdict(case["verdict"])
    found = f"{result.verdict.value}, median delay {result.median_delay_ms} ms"
    if result.verdict is not expected:
        return "FAIL", f"expected {expected.value}, got {found}"

    expected_delay = case.get("delay_ms")
    if expected_delay is not None:
        tolerance = case.get("tolerance_ms", DEFAULT_TOLERANCE_MS)
        delay = result.median_delay_ms
        if delay is None or abs(delay - expected_delay) > tolerance:
            return "FAIL", f"expected {expected_delay} ms (+/- {tolerance}), got {found}"

    expected_steps = case.get("steps_ms")
    if expected_steps is not None:
        found_steps = [round(s["jump_ms"]) for s in result.progressive["steps"]]
        found += f", steps {found_steps}"
        tolerance = case.get("step_tolerance_ms", DEFAULT_STEP_TOLERANCE_MS)
        if len(found_steps) != len(expected_steps) or any(
            abs(f - e) > tolerance for f, e in zip(found_steps, expected_steps)
        ):
            return "FAIL", f"expected steps {expected_steps} (+/- {tolerance}), got {found}"

    expected_percent = case.get("drift_percent")
    if expected_percent is not None:
        percent = result.drift["percent"]
        found += f", drift {percent:.3f}%"
        if abs(percent - expected_percent) > expected_percent * DRIFT_PERCENT_REL_TOLERANCE:
            return "FAIL", f"expected drift {expected_percent:.3f}%, got {found}"

    expected_conversion = case.get("conversion")
    if expected_conversion is not None and result.drift["conversion"] != expected_conversion:
        return "FAIL", f"expected {expected_conversion}, got {result.drift['conversion']}"

    expected_edges = case.get("unmatched_edges")
    if expected_edges is not None:
        edges = [edge["edge"] for edge in result.unmatched_edges]
        if edges != expected_edges:
            return "FAIL", f"expected unmatched edges {expected_edges}, got {edges}"
        if edges:
            found += f", unmatched {edges}"

    return "PASS", found


def main() -> int:
    manifest = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MANIFEST
    if not manifest.is_file():
        print(f"Manifest not found: {manifest}")
        print("Copy tools/regression_cases.example.json to that path and edit it.")
        return 2

    cases = json.loads(manifest.read_text(encoding="utf-8"))["cases"]

    initialize()
    set_console_output(False)

    counts: dict[str, int] = {}
    for case in cases:
        started = time.monotonic()
        status, detail = run_case(case)
        counts[status] = counts.get(status, 0) + 1
        elapsed = time.monotonic() - started
        print(f"[{status:<5}] {case['name']} ({elapsed:.0f}s): {detail}", flush=True)

    print("\n" + ", ".join(f"{count} {status}" for status, count in sorted(counts.items())))
    return 1 if counts.get("FAIL") or counts.get("ERROR") else 0


if __name__ == "__main__":
    sys.exit(main())
