"""The plan file: what delay-sync has to do to the dub, from one analysis.

delay-sync (a separate tool) inserts and cuts whole frames without
re-encoding; `delay-sync DUB --plan PLAN` applies a plan in one go. A plan is
a JSON file:

    {
      "plan": "delay-sync", "version": 1, "made_by": "delay-check 1.2.0",
      "verdict": "progressive",
      "reference": {"file": "ref.dts", "length_sec": 2712.256},
      "dub": {"file": "dub.eac3"},
      "delay_ms": 1685,
      "jumps": [{"action": "insert", "at_sec": 513.889, "amount_ms": 2005,
                 "span_sec": [512.1, 515.3],
                 "patch_ref_sec": [515.574, 517.579]}],
      "mutes": [{"edge": "end", "start_sec": 2701.02, "end_sec": 2702.4}],
      "notes": [{"text": "...", "by_hand": true}]
    }

Every time is in the dub file as it is, before any edit, which is how
delay-sync takes them:

- delay_ms: the delay applied to the whole dub first (positive inserts
  silence at the start, negative cuts the start).
- jumps, in order: each one inserts or cuts amount_ms at at_sec, the best
  guess by alignment; span_sec is the stretch it can be anywhere in, for
  delay-sync to find the quietest place inside it. patch_ref_sec is only
  there when the dub lacks a scene and not a pause: what the reference has
  in that place, with sound. The plan only puts silence there; the scene has
  to be taken from the reference by hand (see patches.py).
- mutes: the sound the dub has where the reference is still silent, before
  its first sound or after its last (see AnalysisResult.leftover).
- reference.length_sec: how long the reference's audio track lasts, for
  delay-sync to end the dub there once everything else is done.
- notes: what the analysis pointed out that the plan does not fix. by_hand
  tells what has to be put in or checked by hand (a scene or a recap the dub
  lacks, content that differs, a jump whose place is not sure), which makes
  delay-sync stop, from what is only for information (a window slightly off,
  a stretch barely late).

Only a constant or a progressive delay makes a plan. A speed difference
needs a tempo change, which delay-sync does not do; a delay that is not
constant, or audio that is not related, has nothing to apply. Neither does a
progressive one whose jumps do not explain the file (jumps_doubt): applied,
it would look finished with whole scenes out of place.
"""
import json
from pathlib import Path

from delay_check import __version__
from delay_check.api import AnalysisResult, Verdict
from delay_check.drift import describe_unsure
from delay_check.fileinfo import FileInfo
from delay_check.localization import hard_to_notice, split_silent_dub
from delay_check.patches import describe_patches, list_patches
from delay_check.utils import ms_to_timestamp, sec_to_ms

PLAN_FORMAT = "delay-sync"
PLAN_VERSION = 1


class PlanError(ValueError):
    """The analysis does not make a plan delay-sync can apply."""


def _sec(value: float) -> float:
    return round(float(value), 3)


def _ts(seconds: float) -> str:
    return ms_to_timestamp(sec_to_ms(seconds))


def _span(stretch: dict) -> str:
    return f"{_ts(stretch['start_sec'])} - {_ts(stretch['end_sec'])}"


def why_no_plan(result: AnalysisResult) -> str | None:
    """Why this analysis makes no plan, or None when it does."""
    if result.verdict is Verdict.DRIFT:
        return ("the dub plays at another speed: it needs a tempo change, "
                "which delay-sync does not do")
    if result.verdict is Verdict.NOT_CONSTANT:
        return "the delay is not constant: part of the file has to be checked by hand"
    if result.verdict is Verdict.UNRELATED:
        return "no delay could be established between the files"
    if result.at_a_glance:
        return "the files are two different versions, and where each change is was not looked for"
    if result.verdict is Verdict.PROGRESSIVE:
        if any("dub_sec" not in step for step in result.progressive["steps"]):
            return "a jump could not be located: only the windows it is between are known"
        if result.jumps_doubt is not None:
            return result.jumps_doubt
    if result.ref_length_sec is None:
        return "the length of the reference could not be measured"
    return None


def _notes(result: AnalysisResult) -> list[dict]:
    """What the analysis pointed out that the plan does not fix, and whether
    it leaves something to do by hand. Times are in the reference."""
    notes = []

    def note(text: str, by_hand: bool = True) -> None:
        notes.append({"text": text, "by_hand": by_hand})

    patches = describe_patches(result)
    if patches is not None:
        note(f"{patches[0].upper()}{patches[1:]}: this plan only puts silence there. "
             "Take each one from the reference by hand (patch_ref_sec).")
    for text in describe_unsure(result.progressive):
        note(text)
    for edge in result.unmatched_edges:
        part = "intro" if edge["edge"] == "start" else "ending"
        note(f"The {part} ({_span(edge)} in the reference) does not match: "
             "check it by hand.")
    for stretch in result.differing:
        if result.verdict is Verdict.PROGRESSIVE:
            note(f"{_span(stretch)} in the reference does not match with the jumps "
                 "fixed: the content differs there or a jump is missing.")
        else:
            note(f"{_span(stretch)} in the reference does not match at this delay: "
                 "the content likely differs there.")
    for stretch in result.shifted:
        side = "early" if stretch["off_ms"] > 0 else "late"
        barely = hard_to_notice(stretch["off_ms"])
        note(f"Around {_span(stretch)} in the reference the dub plays "
             f"{abs(stretch['off_ms'])} ms {side}, then goes back to the delay."
             + (" Probably not noticeable." if barely else ""), by_hand=not barely)
    for stretch in result.uncovered:
        before = "before the dub starts" if stretch["edge"] == "start" else "after the dub ends"
        note(f"The reference has sound at {_span(stretch)}, {before}: "
             "the dub is silent there once corrected.")
    for stretch in split_silent_dub(result.silent_dub)[0]:
        note(f"The reference has sound at {_span(stretch)} while the dub is silent: "
             "take it from the reference by hand.")
    for window in result.isolated_windows:
        note(f"The window {_span(window)} in the reference measured "
             f"{window['off_by_ms']:+d} ms off while its neighbours agree.", by_hand=False)
    return notes


def left_by_hand(plan: dict) -> int:
    """How many of the plan's notes leave something to do by hand: with any
    of them delay-sync writes nothing unless asked for a template."""
    return sum(note["by_hand"] for note in plan["notes"])


def _file(info: FileInfo) -> dict:
    entry = {"file": info.name}
    if not info.is_audio and info.track_index is not None:
        entry["track"] = info.track_index
    return entry


def build_plan(result: AnalysisResult, ref_file: FileInfo, dub_file: FileInfo) -> dict:
    """The plan for this analysis; PlanError when it makes none (see
    why_no_plan)."""
    reason = why_no_plan(result)
    if reason is not None:
        raise PlanError(f"No plan: {reason}.")

    jumps = []
    if result.verdict is Verdict.CONSTANT:
        delay_ms = result.median_delay_ms
    else:
        delay_ms = result.progressive["start_delay_ms"]
        patches = {patch["jump"]: patch for patch in list_patches(result)}
        for number, step in enumerate(result.progressive["steps"], start=1):
            first, last = step["span_dub_sec"]
            jump = {
                "action": step["action"],
                "at_sec": _sec(step["dub_sec"]),
                "amount_ms": int(round(abs(step["jump_ms"]))),
                "span_sec": [_sec(max(first, 0.0)), _sec(last)],
            }
            if number in patches:
                patch = patches[number]
                jump["patch_ref_sec"] = [_sec(patch["from_sec"]), _sec(patch["to_sec"])]
            jumps.append(jump)

    return {
        "plan": PLAN_FORMAT,
        "version": PLAN_VERSION,
        "made_by": f"delay-check {__version__}",
        "verdict": result.verdict.value,
        "reference": {**_file(ref_file), "length_sec": _sec(result.ref_length_sec)},
        "dub": _file(dub_file),
        "delay_ms": int(round(delay_ms)),
        "jumps": jumps,
        "mutes": [
            {"edge": stretch["edge"], "start_sec": _sec(max(stretch["dub_start_sec"], 0.0)),
             "end_sec": _sec(stretch["dub_end_sec"])}
            for stretch in result.leftover
        ],
        "notes": _notes(result),
    }


def default_plan_path(dub_file: FileInfo) -> Path:
    """Next to the dub, with its name: dub.eac3 -> dub.json."""
    return dub_file.path.with_suffix(".json")


def write_plan(plan: dict, path: Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
