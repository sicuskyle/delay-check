from dataclasses import dataclass, field

from delay_check.api import AnalysisResult, Verdict
from delay_check.drift import (
    describe_change, describe_pitch, describe_speed_fix, describe_start, describe_step,
    describe_unsure,
)
from delay_check.localization import hard_to_notice, split_silent_dub
from delay_check.patches import describe_patches, describe_versions
from delay_check.utils import ms_to_seconds, ms_to_timestamp, sec_to_ms


DETECTED = "Detected"
NOT_DETECTED = "Not detected"
NOT_CONSTANT = "Not constant"


@dataclass
class Check:
    """One line of the result checklist: a diagnosis, its tag, and the
    key figure for it when there is one.
    """
    name: str
    tag: str
    value: str = ""


@dataclass
class Summary:
    """The verdict of an analysis as plain text, kept free of Qt so the
    wording can be tested without a display. Mirrors the cases the CLI
    prints in cli.delay_check.
    """
    ok: bool
    headline: str
    checks: list[Check]
    details: list[str] = field(default_factory=list)


def _drift_lines(drift: dict) -> list[str]:
    lines = [
        f"Timebase drift: dubbed is {drift['percent']:.3f}% ({drift['ppm']} ppm) "
        f"{drift['direction']} than reference.",
    ]
    if drift.get("conversion"):
        lines.append(f"Matches a frame-rate conversion: {drift['conversion']}.")
    what, command = describe_speed_fix(drift)
    lines.append(f"Delay slope: {drift['slope_ms_per_s']:+.3f} ms per second.")
    pitch = describe_pitch(drift)
    if pitch is not None:
        lines.append(pitch)
    lines.append(f"Correct {what}, not a fixed offset. Suggested: {command}")
    if "delay_after_tempo_ms" in drift:
        lines.append(f"Then apply a delay of {drift['delay_after_tempo_ms']} ms.")
    return lines


def _progressive_lines(progressive: dict, versions: str | None) -> list[str]:
    lines = [
        f"{versions} The delay jumps there: fix each point individually; a fixed offset or a "
        "tempo change will not correct this."
        if versions else
        "Progressive delay: the delay shifts at specific points of the file "
        "(inserted or removed pauses, added or cut scenes). Fix each point "
        "individually; a fixed offset or a tempo change will not correct this.",
    ]
    # What to do: the start delay, then each located jump in order. Steps
    # that could not be located only have their window brackets, which
    # belong to the Details window.
    if "start_delay_ms" in progressive:
        lines.append(f"Start: {describe_start(progressive)} first.")
    lines += [
        f"Jump {i}: {describe_step(step)}."
        for i, step in enumerate(progressive["steps"], start=1)
        if "dub_sec" in step
    ]
    return lines


def _versions_lines(progressive: dict, versions: str) -> list[str]:
    """Two versions as the windows alone show them (see api.two_versions)."""
    return [
        f"{versions} No fixed delay corrects it: it usually has to be done by hand.",
        f"At the first window the delay is {progressive['start_delay_ms']:.0f} ms. It changes "
        "between these times of the reference:",
        *(f"    {describe_change(step)}" for step in progressive["steps"]),
        "There can be more changes: only some windows of the files were compared. Press "
        '"Analyze versions" for a guide to them, to check by hand: about where each one is, '
        "the scenes to take from the reference and what else does not match (on a long film "
        "it takes minutes).",
    ]


def _drift_check(drift: dict | None) -> Check:
    if drift is None:
        return Check("Timebase drift", NOT_DETECTED)
    value = f"{drift['percent']:.3f}% {drift['direction'].lower()} than reference"
    if drift.get("conversion"):
        value += f" ({drift['conversion']})"
    return Check("Timebase drift", DETECTED, value)


def _progressive_check(progressive: dict | None, at_a_glance: bool = False) -> Check:
    if progressive is None:
        return Check("Progressive delay", NOT_DETECTED)
    steps = progressive["steps"]
    least = "at least " if at_a_glance else ""
    return Check(
        "Progressive delay", DETECTED,
        f"{least}{len(steps)} jump(s), from {steps[0]['before_delay_ms']:.0f} "
        f"to {steps[-1]['after_delay_ms']:.0f} ms",
    )


def _edge_lines(result: AnalysisResult) -> list[str]:
    lines = []
    for edge in result.unmatched_edges:
        part = "intro" if edge["edge"] == "start" else "ending"
        lines.append(
            f"The {part} does not match ({ms_to_timestamp(sec_to_ms(edge['start_sec']))} - "
            f"{ms_to_timestamp(sec_to_ms(edge['end_sec']))}): it likely differs between "
            f"the files and the result does not cover it. Check it by hand."
        )
    return lines


def _isolated_lines(result: AnalysisResult) -> list[str]:
    return [
        f"The window {ms_to_timestamp(sec_to_ms(window['start_sec']))} - "
        f"{ms_to_timestamp(sec_to_ms(window['end_sec']))} measured {window['delay_ms']} ms "
        f"({window['off_by_ms']:+d} ms off) while the windows on both sides agree: usually "
        "a stretch with little shared sound (dialogue only, silence). Check it by hand."
        for window in result.isolated_windows
    ]


def _jumps_doubt_lines(result: AnalysisResult) -> list[str]:
    if result.jumps_doubt is None:
        return []
    return [
        f"Do not apply these jumps as they are: {result.jumps_doubt}. The files may be "
        "different cuts (a Director's Cut, an extended version)."
    ]


def _patch_lines(result: AnalysisResult) -> list[str]:
    patches = describe_patches(result)
    if patches is None:
        return []
    if describe_versions(result) is not None:
        # The first line already counts them.
        return [
            "Silence would leave those scenes mute: take each one from the reference, at the "
            "times given with the jump."
        ]
    return [
        f"{patches[0].upper()}{patches[1:]}: silence would leave them mute. Take each one from "
        "the reference, at the times given with the jump."
    ]


def _differing_lines(result: AnalysisResult) -> list[str]:
    if result.differing and result.verdict is Verdict.PROGRESSIVE:
        spans = ", ".join(
            f"{ms_to_timestamp(sec_to_ms(stretch['start_sec']))} - "
            f"{ms_to_timestamp(sec_to_ms(stretch['end_sec']))}"
            for stretch in result.differing
        )
        return [
            f"With the jumps fixed, the reference still does not match at {spans}: the "
            "content differs there (a replaced scene, other music) or a jump is missing. "
            "Check those parts by hand."
        ]
    return [
        f"{ms_to_timestamp(sec_to_ms(stretch['start_sec']))} - "
        f"{ms_to_timestamp(sec_to_ms(stretch['end_sec']))} does not match at this delay: "
        "the content likely differs there (a replaced scene, other credits). Check it by hand."
        for stretch in result.differing
    ]


def _shifted_lines(result: AnalysisResult) -> list[str]:
    return [
        f"Around {ms_to_timestamp(sec_to_ms(stretch['start_sec']))} - "
        f"{ms_to_timestamp(sec_to_ms(stretch['end_sec']))} the dub plays "
        f"{abs(stretch['off_ms'])} ms {'early' if stretch['off_ms'] > 0 else 'late'}, then goes "
        "back to this delay, which does not fix that part. "
        + ("Sound this little late is probably not noticeable."
           if hard_to_notice(stretch["off_ms"]) else "Check it by hand.")
        for stretch in result.shifted
    ]


def _uncovered_lines(result: AnalysisResult) -> list[str]:
    return [
        f"The reference has sound at {ms_to_timestamp(sec_to_ms(stretch['start_sec']))} - "
        f"{ms_to_timestamp(sec_to_ms(stretch['end_sec']))}, "
        f"{'before the dub starts' if stretch['edge'] == 'start' else 'after the dub ends'}: "
        "once corrected, the dub is silent there. If it is a logo or an intro, add it to "
        "the dub by hand."
        for stretch in result.uncovered
    ]


def _leftover_lines(result: AnalysisResult) -> list[str]:
    return [
        f"The dub has sound at {ms_to_timestamp(sec_to_ms(stretch['dub_start_sec']))} - "
        f"{ms_to_timestamp(sec_to_ms(stretch['dub_end_sec']))} "
        f"({ms_to_timestamp(sec_to_ms(stretch['start_sec']))} - "
        f"{ms_to_timestamp(sec_to_ms(stretch['end_sec']))} once corrected) while the "
        f"reference is still silent, "
        f"{'before its first sound' if stretch['edge'] == 'start' else 'after its last sound'}. "
        "Mute that part of the dub for a clean "
        f"{'start' if stretch['edge'] == 'start' else 'ending'}."
        for stretch in result.leftover
    ]


def _silent_dub_lines(result: AnalysisResult) -> list[str]:
    lacking, minor = split_silent_dub(result.silent_dub)
    return [
        f"The reference has sound at {ms_to_timestamp(sec_to_ms(stretch['start_sec']))} - "
        f"{ms_to_timestamp(sec_to_ms(stretch['end_sec']))} while the dub is silent. "
        + ("The dub lacks that part: add it by hand." if stretch["edge"] == "middle"
           else "If it is a recap, a logo or credits, add it to the dub by hand.")
        for stretch in lacking
    ] + [
        f"For information: the reference has sound at "
        f"{ms_to_timestamp(sec_to_ms(stretch['start_sec']))} - "
        f"{ms_to_timestamp(sec_to_ms(stretch['end_sec']))} while the dub is silent. "
        "It does not affect the result; listen to that part if it matters."
        for stretch in minor
    ]


def describe(result: AnalysisResult) -> Summary:
    summary = _describe(result)
    summary.details += (
        _jumps_doubt_lines(result) + describe_unsure(result.progressive)
        + _patch_lines(result) + _isolated_lines(result)
        + _edge_lines(result) + _differing_lines(result)
        + _shifted_lines(result) + _uncovered_lines(result) + _leftover_lines(result)
        + _silent_dub_lines(result)
    )
    return summary


def _describe(result: AnalysisResult) -> Summary:
    verdict = result.verdict
    delay = result.median_delay_ms

    # A delay trusted as constant is the whole answer, as in the CLI: drift
    # and progressive findings are only reported when it is not.
    if verdict is Verdict.CONSTANT:
        return Summary(
            True, "Constant delay found",
            [
                Check("Constant delay", DETECTED, f"{delay} ms ({ms_to_seconds(delay)} s)"),
                _drift_check(None),
                _progressive_check(None),
            ],
            [
                f"Correlated windows: {len(result.correlated_delays)}/{len(result.segments)}",
                f"Confidence: {result.confidence_percent}%",
            ],
        )

    # Only the finding the verdict settled on is shown as detected.
    drift = result.drift if verdict is Verdict.DRIFT else None
    progressive = result.progressive if verdict is Verdict.PROGRESSIVE else None

    if delay is None:
        constant = Check("Constant delay", NOT_DETECTED)
    else:
        constant = Check(
            "Constant delay", NOT_CONSTANT,
            f"about {delay} ms, confidence {result.confidence_percent}%",
        )

    if verdict is Verdict.DRIFT:
        headline = "The delay changes steadily over time"
        details = _drift_lines(drift)
        if result.progressive is not None:
            # Edits on top of the speed difference.
            details.append(
                "After the tempo correction and that delay, the delay still jumps "
                "(sizes are for the corrected dub; times in the reference):"
            )
            details += [
                f"Jump {i}: {describe_step(step)}."
                for i, step in enumerate(result.progressive["steps"], start=1)
            ]
    elif verdict is Verdict.PROGRESSIVE:
        versions = describe_versions(result)
        headline = "Two different versions" if versions else "The delay jumps at specific points"
        details = (
            _versions_lines(progressive, versions) if result.at_a_glance
            else _progressive_lines(progressive, versions)
        )
    elif verdict is Verdict.UNRELATED:
        headline = "No reliable delay found"
        details = [
            "The audio files may not be related content, or they are different "
            "cuts/versions with added, removed or reordered scenes."
        ]
    else:
        headline = "The delay is not constant"
        details = [
            "Review the audio files visually. Steady drift and stepped delay are "
            "ruled out; likely part of the file differs in content, or too few "
            "windows correlated to confirm a single delay."
        ]

    return Summary(
        False, headline,
        [constant, _drift_check(drift), _progressive_check(progressive, result.at_a_glance)],
        details,
    )
