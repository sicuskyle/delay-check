"""Runs the analysis over a corpus of real file pairs and checks each
verdict against the one recorded for it. Meant to be run by hand before and
after touching thresholds or the correlation; it needs the real media, so it
is not part of the test suite or CI.

    python tools/regression.py [manifest.json]

The manifest defaults to tools/regression_cases.json (not versioned: it
holds paths on your machine). See tools/regression_cases.example.json.

A case with "both_ways": true is also run with reference and dubbed
swapped, and that run must give the mirrored answer (see swapped()).
"""
import asyncio
import json
import sys
import time
from pathlib import Path

from delay_check.api import analyze, evaluate, two_versions, Verdict
from delay_check.commons import set_console_output
from delay_check.drift import KNOWN_CONVERSIONS
from delay_check.patches import list_patches
from delay_check.utils import (
    initialize, check_file, FileValidationError, AudioProcessingError
)


DEFAULT_MANIFEST = Path(__file__).parent / "regression_cases.json"
DEFAULT_TOLERANCE_MS = 20
DEFAULT_STEP_TOLERANCE_MS = 40
DRIFT_PERCENT_REL_TOLERANCE = 0.05
# How far outside its reported span a located jump may be (s).
POSITION_TOLERANCE_SEC = 0.1
# How far (ms) a shifted stretch may measure from the recorded one.
SHIFT_TOLERANCE_MS = 15


def run_case(case: dict) -> tuple[str, str]:
    """Returns (status, detail), status being PASS, FAIL, SKIP or ERROR."""
    reference, dubbed = Path(case["reference"]), Path(case["dubbed"])
    missing = [str(path) for path in (reference, dubbed) if not path.is_file()]
    if missing:
        return "SKIP", f"file not found: {', '.join(missing)}"

    try:
        ref_info = check_file(reference, "reference", case.get("reference_track", 1))
        dub_info = check_file(dubbed, "dubbed", case.get("dubbed_track", 1))
        result = asyncio.run(analyze(ref_info, dub_info, versions_detail=True))
    except (FileValidationError, AudioProcessingError) as e:
        return "ERROR", str(e)

    expected = Verdict(case["verdict"])
    found = f"{result.verdict.value}, median delay {result.median_delay_ms} ms"
    if result.verdict is not expected:
        return "FAIL", f"expected {expected.value}, got {found}"

    # The cases run in full; whether a normal analysis would have stopped at
    # "two different versions" is told by the same windows. Always checked:
    # it must not happen to any other pair.
    versions = two_versions(evaluate(result.segments, result.speed))
    if versions:
        found += ", two versions"
    if versions != case.get("versions", False):
        return "FAIL", f"expected two versions {case.get('versions', False)}, got {found}"

    expected_delay = case.get("delay_ms")
    if expected_delay is not None:
        tolerance = case.get("tolerance_ms", DEFAULT_TOLERANCE_MS)
        delay = result.median_delay_ms
        if delay is None or abs(delay - expected_delay) > tolerance:
            return "FAIL", f"expected {expected_delay} ms (+/- {tolerance}), got {found}"

    expected_steps = case.get("steps_ms")
    if expected_steps is not None:
        if result.progressive is None:
            return "FAIL", f"expected steps {expected_steps}, got none, {found}"
        found_steps = [round(s["jump_ms"]) for s in result.progressive["steps"]]
        found += f", steps {found_steps}"
        tolerance = case.get("step_tolerance_ms", DEFAULT_STEP_TOLERANCE_MS)
        if len(found_steps) != len(expected_steps) or any(
            abs(f - e) > tolerance for f, e in zip(found_steps, expected_steps)
        ):
            return "FAIL", f"expected steps {expected_steps} (+/- {tolerance}), got {found}"

    expected_positions = case.get("step_positions_dub_sec")
    if expected_positions is not None:
        steps = result.progressive["steps"]
        if any("dub_sec" not in step for step in steps):
            return "FAIL", f"jumps were not located, got {found}"
        errors = []
        for step, position in zip(steps, expected_positions):
            first, last = step["span_dub_sec"]
            if not first - POSITION_TOLERANCE_SEC <= position <= last + POSITION_TOLERANCE_SEC:
                return "FAIL", (
                    f"jump expected at {position:.3f} s in the dub, located at "
                    f"{step['dub_sec']:.3f} s (span {first:.3f}-{last:.3f}), got {found}"
                )
            errors.append(step["dub_sec"] - position)
        found += ", located " + ", ".join(
            f"{e:+.3f}s (span {s['span_dub_sec'][1] - s['span_dub_sec'][0]:.2f}s)"
            for e, s in zip(errors, steps)
        )

    expected_percent = case.get("drift_percent")
    if expected_percent is not None:
        percent = result.drift["percent"]
        found += f", drift {percent:.3f}%"
        if abs(percent - expected_percent) > expected_percent * DRIFT_PERCENT_REL_TOLERANCE:
            return "FAIL", f"expected drift {expected_percent:.3f}%, got {found}"

    expected_conversion = case.get("conversion")
    if expected_conversion is not None and result.drift["conversion"] != expected_conversion:
        return "FAIL", f"expected {expected_conversion}, got {result.drift['conversion']}"

    pitch = (result.drift or {}).get("pitch")
    if pitch is not None:
        found += f", pitch {pitch}"
    expected_pitch = case.get("pitch")
    if expected_pitch is not None and pitch != expected_pitch:
        return "FAIL", f"expected the pitch {expected_pitch}, got {found}"

    # Shown even when not checked, so a warning nobody expected stands out.
    edges = [edge["edge"] for edge in result.unmatched_edges]
    if edges:
        found += f", unmatched {edges}"
    expected_edges = case.get("unmatched_edges")
    if expected_edges is not None and edges != expected_edges:
        return "FAIL", f"expected unmatched edges {expected_edges}, got {found}"

    # Likewise for jumps that should not be applied as they are.
    if result.jumps_doubt is not None:
        found += f", doubtful jumps ({result.jumps_doubt})"
    doubt = case.get("doubtful_jumps")
    if doubt is not None and doubt != (result.jumps_doubt is not None):
        return "FAIL", f"expected doubtful jumps {doubt}, got {found}"

    # Likewise for small jumps whose place is not sure.
    steps = result.progressive["steps"] if result.progressive is not None else []
    unsure = [i for i, step in enumerate(steps, start=1) if "unsure_ref_sec" in step]
    if unsure:
        found += f", unsure jumps {unsure}"
    if "unsure_jumps" in case and unsure != case["unsure_jumps"]:
        return "FAIL", f"expected unsure jumps {case['unsure_jumps']}, got {found}"

    # Likewise for the jumps that are scenes only the reference has.
    patches = [patch["jump"] for patch in list_patches(result)]
    if patches:
        found += f", {len(patches)} patches"
    expected_patches = case.get("patches")
    if expected_patches is not None and len(patches) != expected_patches:
        return "FAIL", f"expected {expected_patches} patches, got jumps {patches}, {found}"

    # Likewise for stretches whose content differs.
    if result.differing:
        found += ", differing " + ", ".join(
            f"{s['start_sec']:.0f}-{s['end_sec']:.0f}s" for s in result.differing
        )
    expected_differing = case.get("differing")
    if expected_differing is not None and len(result.differing) != expected_differing:
        return "FAIL", f"expected {expected_differing} differing stretch(es), got {found}"

    # Likewise for stretches shifted from the delay (constant verdict only).
    shifts = [stretch["off_ms"] for stretch in result.shifted]
    if shifts:
        found += ", shifted " + ", ".join(
            f"{s['off_ms']:+d} ms at {s['start_sec']:.0f}-{s['end_sec']:.0f}s"
            for s in result.shifted
        )
    expected_shifts = case.get("shifted_ms")
    if expected_shifts is not None and (
        len(shifts) != len(expected_shifts)
        or any(abs(s - e) > SHIFT_TOLERANCE_MS for s, e in zip(shifts, expected_shifts))
    ):
        return "FAIL", f"expected shifts {expected_shifts}, got {found}"

    # Likewise for sound only the reference has at an edge.
    uncovered = [stretch["edge"] for stretch in result.uncovered]
    if uncovered:
        found += ", uncovered " + ", ".join(
            f"{s['edge']} {s['start_sec']:.1f}-{s['end_sec']:.1f}s" for s in result.uncovered
        )
    expected_uncovered = case.get("uncovered")
    if expected_uncovered is not None and uncovered != expected_uncovered:
        return "FAIL", f"expected uncovered edges {expected_uncovered}, got {found}"

    # And for sound the dub has where the reference is still silent.
    leftover = [stretch["edge"] for stretch in result.leftover]
    if leftover:
        found += ", leftover " + ", ".join(
            f"{s['edge']} {s['dub_start_sec']:.1f}-{s['dub_end_sec']:.1f}s in the dub"
            for s in result.leftover
        )
    expected_leftover = case.get("leftover")
    if expected_leftover is not None and leftover != expected_leftover:
        return "FAIL", f"expected leftover edges {expected_leftover}, got {found}"

    # And for sound the dub is silent under.
    silent_dub = [stretch["edge"] for stretch in result.silent_dub]
    if silent_dub:
        found += ", silent dub " + ", ".join(
            f"{s['edge']} {s['start_sec']:.1f}-{s['end_sec']:.1f}s" for s in result.silent_dub
        )
    expected_silent_dub = case.get("silent_dub")
    if expected_silent_dub is not None and silent_dub != expected_silent_dub:
        return "FAIL", f"expected silent dub {expected_silent_dub}, got {found}"

    return "PASS", found


def _invert_conversion(label: str) -> str:
    """"23.976 -> 25 fps" becomes "25 -> 23.976 fps"."""
    source, target = label.removesuffix(" fps").split(" -> ")
    return f"{target} -> {source} fps"


def swapped(case: dict) -> dict:
    """The same case with reference and dubbed swapped, and what the result
    should then be:

    - every delay and jump with the opposite sign, the conversion the other
      way round; the verdict does not change;
    - a jump on top of a conversion is sized for the corrected dub, which is
      now the other file: -N * ratio one way is N the other way, so the
      mirrored size is -size / ratio;
    - each jump is now where it was in the old reference: its old dub time
      (times the ratio, with a conversion) plus the delay before it (the
      start delay and the jumps before);
    - the drift percent is left out (measured against the other file, its
      value changes slightly), and so are the notes on the edges and the
      number of patches: content on only one side (a recap, a scene) is an
      intro that does not match, sound the dub lacks or a patch one way, and
      plain extra content the other.
    """
    mirror = dict(case)
    mirror["name"] = f"{case['name']} (swapped)"
    mirror["reference"], mirror["dubbed"] = case["dubbed"], case["reference"]
    mirror["reference_track"] = case.get("dubbed_track", 1)
    mirror["dubbed_track"] = case.get("reference_track", 1)
    if "delay_ms" in case:
        mirror["delay_ms"] = -case["delay_ms"]
    if "shifted_ms" in case:
        mirror["shifted_ms"] = [-shift for shift in case["shifted_ms"]]
    ratio = KNOWN_CONVERSIONS[case["conversion"]] if "conversion" in case else 1.0
    if "steps_ms" in case:
        mirror["steps_ms"] = [round(-step / ratio) for step in case["steps_ms"]]
    if "conversion" in case:
        mirror["conversion"] = _invert_conversion(case["conversion"])
    positions = case.get("step_positions_dub_sec")
    if positions is not None and "start_delay_ms" in case:
        # With a conversion, delays and jumps are for the corrected dub: a
        # point at dub time d is at d * ratio there, and the reference has
        # it that plus the delay.
        delay = case["start_delay_ms"]
        moved = []
        for position, step in zip(positions, case["steps_ms"]):
            moved.append(round(position * ratio + delay / 1000, 3))
            delay += step
        mirror["step_positions_dub_sec"] = moved
        mirror["start_delay_ms"] = round(-case["start_delay_ms"] / ratio)
    else:
        mirror.pop("step_positions_dub_sec", None)
    for key in (
        "drift_percent", "unmatched_edges", "doubtful_jumps", "uncovered", "leftover",
        "silent_dub", "patches", "unsure_jumps", "both_ways",
    ):
        mirror.pop(key, None)
    return mirror


def main() -> int:
    manifest = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MANIFEST
    if not manifest.is_file():
        print(f"Manifest not found: {manifest}")
        print("Copy tools/regression_cases.example.json to that path and edit it.")
        return 2

    cases = []
    for case in json.loads(manifest.read_text(encoding="utf-8"))["cases"]:
        cases.append(case)
        # Swapping reference and dubbed must give the mirrored answer.
        if case.get("both_ways"):
            cases.append(swapped(case))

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
