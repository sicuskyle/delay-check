import asyncio
import logging
import statistics
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from delay_check.config import get_config
from delay_check.confidence import (
    _largest_agreement_cluster, calculate_confidence, mark_reliable
)
from delay_check.drift import (
    KNOWN_CONVERSIONS, analyze_timebase_drift, detect_progressive_delay, drift_from_fit,
)
from delay_check.fileinfo import FileInfo
from delay_check.localization import (
    PROBE_SEC, SCENE_JUMP_MS, _common_span, _Files, edge_matches, jumps_out_of_order,
    leftover_sound, locate_steps, needs_patch, quiet_point, recheck_windows,
    silent_dub_sound, sound_beside, sweep_between_jumps, sweep_content,
    uncovered_sound, unsure_stretch,
)
from delay_check.pitch import MIN_SPEED_DIFFERENCE, pitch_change
from delay_check.speed import detect_speed_ratio, settle_ratio
from delay_check.utils import (
    AudioProcessingError, discard_samples, get_sample_pair, sample_length_sec,
)
from delay_check.windowing import segment_delays


class Verdict(Enum):
    """The single diagnosis an analysis ends in."""
    CONSTANT = "constant"          # one delay holds for the whole file
    DRIFT = "drift"                # the delay changes steadily (speed mismatch)
    PROGRESSIVE = "progressive"    # the delay jumps at specific points
    NOT_CONSTANT = "not_constant"  # a delay exists but part of the file leaves it
    UNRELATED = "unrelated"        # no delay could be established at all


# Fewer windows than this measuring something real is not enough to say
# anything about the pair.
MIN_RELIABLE_WINDOWS = 3

# A constant delay has to be seen in at least this fraction of the windows.
MIN_CONSTANT_COVERAGE = 0.5

# When more than this fraction of the reference still does not match with
# every jump fixed, the jumps are not to be applied (see _check_jumps). Two
# cuts of a film with about 55 changes left 5%; two other pairs with 13 and 17,
# and real dubs with 4 to 12 scenes taken out, 0 to 2%.
MAX_UNEXPLAINED = 0.03

# A single window may leave an otherwise constant delay by up to this much
# (when the windows on both sides agree) without changing the verdict; it is
# reported for review instead. Seen on real material: a stretch with only
# dialogue and no shared music or effects, where the correlation lines up
# English syllables with Spanish ones and lands 100-230 ms off. A scene that
# really differs moves the delay by seconds and still makes it not constant.
ISOLATED_MAX_MS = 250

# The conversions too small for the speed probes, and how many intervals
# between windows have to hold their delay without one of them to call it
# (see _small_speed_with_jumps). On a real episode slowed down 0.1%, with 5
# jumps and two windows that measured nothing, 3 did.
SMALL_CONVERSIONS = (
    KNOWN_CONVERSIONS["23.976 -> 24 fps"], KNOWN_CONVERSIONS["24 -> 23.976 fps"],
)
MIN_HELD_INTERVALS = 3

# Of two conversions 0.1% apart, the windows alone tell the right one when what
# it leaves is at most this fraction of what the other does. When they told
# wrong, on two dubs with jumps, it was 0.80 to 0.97.
CLEAR_UNEVENNESS = 0.5

# Changes of a whole scene the windows have to show for the analysis to stop
# at "two different versions" (see two_versions). A missing opening song or a
# single scene is quick to locate and to fix.
MIN_VERSION_CHANGES = 3


@dataclass
class AnalysisResult:
    """Everything the analysis found, with no presentation attached, so the
    CLI and the GUI can each render the same outcome their own way.
    """
    segments: list[dict]
    verdict: Verdict = Verdict.UNRELATED
    median_delay_ms: int | None = None
    # Delays of the windows that measured something real (see mark_reliable).
    correlated_delays: list[int] = field(default_factory=list)
    # With a speed difference that can be heard, "pitch" tells whether the pitch
    # moved with it (see pitch.pitch_change).
    drift: dict | None = None
    # A located jump also says whether it is a scene only the reference has
    # ("patch"; see localization.needs_patch and patches.py), and the stretch
    # it could be anywhere in when nothing nearby tells where it is
    # ("unsure_ref_sec"; see localization.unsure_stretch).
    progressive: dict | None = None
    # The windows alone showed two versions of a film and nothing else was
    # looked at (see two_versions and run): the jumps are only what changes
    # from one window to the next, so there can be more, and none is located.
    at_a_glance: bool = False
    confidence_percent: float | None = None
    out_of_sync: list[dict] = field(default_factory=list)
    # The frame-rate conversion check (see speed.detect_speed_ratio).
    speed: dict | None = None
    # The first and/or last window when they measured nothing while the rest
    # did: the intro or the ending likely differs between the two files.
    unmatched_edges: list[dict] = field(default_factory=list)
    # With a constant verdict, single windows that left the delay slightly
    # while their neighbours agreed (see ISOLATED_MAX_MS): worth a look.
    isolated_windows: list[dict] = field(default_factory=list)
    # With a constant verdict, stretches whose content the dub does not have
    # at that delay (a replaced scene, other credits), as {"start_sec",
    # "end_sec"} in the reference; see localization.sweep_content. With a
    # progressive one that jumps by whole scenes, those that do not match
    # with every jump fixed; see localization.sweep_between_jumps.
    differing: list[dict] = field(default_factory=list)
    # With a progressive verdict, why the jumps found should not be applied
    # as they are; None when nothing speaks against them.
    jumps_doubt: str | None = None
    # With a constant verdict, stretches the dub does have but shifted by
    # "off_ms" from that delay, coming back to it afterwards; same shape
    # plus "off_ms" (positive: the dub plays early there).
    shifted: list[dict] = field(default_factory=list)
    # Sound the reference has before the dub starts or after it ends, once
    # the delay is applied: the dub is silent there (a logo, an intro only
    # the reference has). {"edge", "start_sec", "end_sec"} in the
    # reference; see localization.uncovered_sound.
    uncovered: list[dict] = field(default_factory=list)
    # The opposite: sound the dub still has once corrected where the
    # reference is silent, before its first sound or after its last (the
    # rest of an intro only the dub has). Muting it leaves the edge clean.
    # Also has "dub_start_sec"/"dub_end_sec" in the dub file as it is; see
    # localization.leftover_sound.
    leftover: list[dict] = field(default_factory=list)
    # Sound the reference has while the dub, which is there, is silent. It
    # does not change the delay; when short it is only for information (see
    # localization.split_silent_dub). {"edge", "start_sec", "end_sec"} in the
    # reference, "edge" also being "middle"; see
    # localization.silent_dub_sound.
    silent_dub: list[dict] = field(default_factory=list)
    # How long the reference's audio track lasts, in seconds: the length of
    # its extracted sample, which is the whole track decoded. Headers cannot
    # give it for every format (raw AAC only estimates it from the bitrate,
    # raw DTS and FLAC have none). Set by run(); the plan ends the dub there
    # (see plan.py).
    ref_length_sec: float | None = None
    # The extracted audio the windows were read from; set by analyze().
    ref_sample: Path | None = None
    dub_sample: Path | None = None

    @property
    def is_constant(self) -> bool:
        return self.verdict is Verdict.CONSTANT

    @property
    def delay_ms(self) -> int | None:
        """The delay to apply, or None when no single constant delay is
        trustworthy (unrelated audio, drift, progressive jumps, edits).
        """
        return self.median_delay_ms if self.is_constant else None


def _unmatched_edges(segment_results: list[dict]) -> list[dict]:
    """The first and last windows, when they measured nothing although the
    windows next to them did. Intros and endings are where the two tracks
    most often differ in content (a dubbed opening song, other credits), and
    the verdict then only covers what is in between. When the edge window
    did measure, run() still checks its outermost stretch (see
    _check_edge_probes).
    """
    if len(segment_results) < MIN_RELIABLE_WINDOWS:
        return []
    ordered = sorted(segment_results, key=lambda s: s["StartSec"])
    edges = []
    for name, edge, neighbour in (
        ("start", ordered[0], ordered[1]),
        ("end", ordered[-1], ordered[-2]),
    ):
        if not edge["Reliable"] and neighbour["Reliable"]:
            edges.append({"edge": name, "start_sec": edge["StartSec"], "end_sec": edge["EndSec"]})
    return edges


def _without_speed(reliable: list[dict], ratio: float) -> list[dict]:
    """The windows with what the speed difference alone accounts for taken
    out of their delays: flat if nothing else changes, stepped at any edit.
    """
    return [
        dict(s, Delay=s["Delay"] - (s["StartSec"] + s["EndSec"]) / 2 * (1 - 1 / ratio) * 1000)
        for s in reliable
    ]


def _changes(segments: list[dict]) -> list[float]:
    """How much the delay moves between each two neighbouring windows."""
    ordered = sorted(segments, key=lambda s: s["StartSec"])
    return [abs(b["Delay"] - a["Delay"]) for a, b in zip(ordered, ordered[1:])]


def _unevenness(segments: list[dict], tolerance_ms: float) -> tuple[float, float]:
    """How far the windows are from holding a delay between jumps; the
    smallest is the right speed. A jump counts as tolerance_ms whatever its
    size, so it weighs the same at any speed and the stretches in between
    decide: they only hold at the right one. The median change alone, which
    only breaks ties here, picked a wrong speed on an episode with jumps in
    more than half of the intervals, as it was then the size of a jump.
    """
    changes = _changes(segments)
    if not changes:
        return 0.0, 0.0
    return sum(min(change, tolerance_ms) for change in changes), statistics.median(changes)


def _jumps_on_speed(reliable: list[dict], ratio: float, tolerance_ms: float):
    """(drift, progressive) for a dub that plays `ratio` times faster and
    was also edited: the line is the speed's own, and the jumps are on top
    of it, sized for after the tempo correction (an edit of N ms in the
    sped-up dub is N * ratio once slowed back). None when what is left
    without the speed does not jump.
    """
    steps = detect_progressive_delay(_without_speed(reliable, ratio), tolerance_ms)
    if steps is None:
        return None
    drift = drift_from_fit(1000.0 * (1 - 1 / ratio), steps["start_delay_ms"], 1.0)
    scaled = [
        dict(
            step,
            before_delay_ms=step["before_delay_ms"] * ratio,
            after_delay_ms=step["after_delay_ms"] * ratio,
            jump_ms=step["jump_ms"] * ratio,
        )
        for step in steps["steps"]
    ]
    return drift, dict(
        steps,
        steps=scaled,
        start_delay_ms=drift["delay_after_tempo_ms"],
        total_jump_ms=sum(step["jump_ms"] for step in scaled),
    )


def _small_speed_with_jumps(reliable: list[dict], hold_ms: float, tolerance_ms: float):
    """(drift, progressive) for a 0.1% conversion (24 <-> 23.976) with jumps
    on top, or None. It is too small for the speed probes to tell, and with
    jumps its windows are on no line. But without it they hold between the
    jumps, which they do not as measured: at least MIN_HELD_INTERVALS have
    to hold within hold_ms, and more than do without removing anything.
    """
    def held(segments):
        return sum(change <= hold_ms for change in _changes(segments))

    best = max(SMALL_CONVERSIONS, key=lambda r: held(_without_speed(reliable, r)))
    count = held(_without_speed(reliable, best))
    if count < MIN_HELD_INTERVALS or count <= held(reliable):
        return None
    return _jumps_on_speed(reliable, best, tolerance_ms)


def _near_conversions(ratio: float) -> list[float]:
    """The known conversions the probes cannot tell from ratio."""
    return [r for r in KNOWN_CONVERSIONS.values() if abs(r / ratio - 1) < 0.005]


def _conversion_drift(
    reliable: list[dict], ratio: float, tolerance_ms: float, settled: float | None = None,
):
    """(drift, progressive) for a dub with a frame-rate conversion.

    The conversions closest to the one the probes picked (25/23.976 and
    25/24 are only 0.1% apart and probe almost alike) are each taken out of
    the windows; the right one leaves a rest that holds (see _unevenness).
    settled is the one already told by other means (see _settle_conversion).
    When that rest still jumps, the dub was also edited (see
    _jumps_on_speed).
    """
    if len(reliable) < 2:
        # Too few windows: describe the conversion; what is left after it
        # is unknown.
        drift = drift_from_fit(1000.0 * (1 - 1 / ratio), 0.0, 0.0)
        del drift["delay_after_tempo_ms"]
        return drift, None

    ratio = settled or min(
        _near_conversions(ratio) or [ratio],
        key=lambda r: _unevenness(_without_speed(reliable, r), tolerance_ms),
    )
    edited = _jumps_on_speed(reliable, ratio, tolerance_ms)
    if edited is None:
        return analyze_timebase_drift(reliable, force=True), None
    return edited


def _small_isolated(reliable: list[dict], tolerance_ms: float) -> list[dict]:
    """Windows that leave the delay by more than tolerance_ms but at most
    ISOLATED_MAX_MS, while the windows on both sides agree with each other.
    """
    ordered = sorted(reliable, key=lambda s: s["StartSec"])
    isolated = []
    for before, window, after in zip(ordered, ordered[1:], ordered[2:]):
        neighbours = (before["Delay"] + after["Delay"]) / 2
        off_by = abs(window["Delay"] - neighbours)
        if (
            abs(before["Delay"] - after["Delay"]) <= tolerance_ms
            and abs(window["Delay"] - before["Delay"]) > tolerance_ms
            and abs(window["Delay"] - after["Delay"]) > tolerance_ms
            and off_by <= ISOLATED_MAX_MS
        ):
            isolated.append(window)
    return isolated


def _constant_delay(
    reliable: list[dict], total_windows: int, config
) -> tuple[int, float, list[dict], bool]:
    """(median, confidence, out_of_sync, holds): the median comes from the
    largest cluster of agreeing windows; holds says whether they make one
    constant delay.
    """
    tolerance = config.drift_tolerance
    delays = [s["Delay"] for s in reliable]
    cluster = _largest_agreement_cluster(delays, tolerance["excellent"])
    median = int(round(statistics.median(cluster)))
    confidence, out_of_sync = calculate_confidence(delays, anchor=median)
    holds = (
        not out_of_sync
        and len(reliable) / total_windows >= MIN_CONSTANT_COVERAGE
        and confidence >= config.constant_confidence_percent
    )
    return median, confidence, out_of_sync, holds


def evaluate(segment_results: list[dict], speed: dict | None = None) -> AnalysisResult:
    """The one place that decides the diagnosis; the CLI and the GUI only
    render it. Marks each window's "Reliable" flag as a side effect.

    Order: a frame-rate conversion found up front is the answer; then too
    little evidence means unrelated; then constant, steady drift, a 0.1%
    speed difference with jumps on top, jumps alone, and
    whatever is left is not constant.
    """
    config = get_config()
    tolerance = config.drift_tolerance
    result = AnalysisResult(segments=segment_results, speed=speed)

    flags = mark_reliable(segment_results, config.confidence_threshold, tolerance["excellent"])
    for segment, reliable in zip(segment_results, flags):
        segment["Reliable"] = reliable
    reliable = [s for s in segment_results if s["Reliable"]]
    result.correlated_delays = [s["Delay"] for s in reliable]
    result.unmatched_edges = _unmatched_edges(segment_results)

    if speed is not None and speed.get("label"):
        result.verdict = Verdict.DRIFT
        result.drift, result.progressive = _conversion_drift(
            reliable, speed["ratio"], tolerance["poor"], speed.get("settled")
        )
        return result

    if len(reliable) < MIN_RELIABLE_WINDOWS:
        return result

    total = len(segment_results)
    (result.median_delay_ms, result.confidence_percent,
     result.out_of_sync, holds) = _constant_delay(reliable, total, config)
    if holds:
        result.verdict = Verdict.CONSTANT
        return result

    # Constant except for single windows slightly off: still constant, with
    # those windows pointed out.
    isolated = _small_isolated(reliable, tolerance["poor"])
    if isolated:
        steady = [s for s in reliable if s not in isolated]
        median, confidence, out_of_sync, holds = _constant_delay(steady, total, config)
        if holds:
            result.verdict = Verdict.CONSTANT
            result.median_delay_ms, result.confidence_percent = median, confidence
            result.out_of_sync = out_of_sync
            result.isolated_windows = [
                {
                    "start_sec": s["StartSec"], "end_sec": s["EndSec"],
                    "delay_ms": s["Delay"], "off_by_ms": s["Delay"] - median,
                }
                for s in isolated
            ]
            return result

    result.drift = analyze_timebase_drift(reliable, tolerance["poor"])
    if result.drift is not None:
        result.verdict = Verdict.DRIFT
        return result

    edited = _small_speed_with_jumps(reliable, tolerance["excellent"], tolerance["poor"])
    if edited is not None:
        result.verdict = Verdict.DRIFT
        result.drift, result.progressive = edited
        return result

    result.progressive = detect_progressive_delay(reliable, tolerance["poor"])
    if result.progressive is not None:
        result.verdict = Verdict.PROGRESSIVE
        return result

    result.verdict = Verdict.NOT_CONSTANT
    return result


def two_versions(result: AnalysisResult) -> bool:
    """Whether the windows alone tell that the files are two versions of the
    same thing: from one to the next, the delay changes by a whole scene at
    least MIN_VERSION_CHANGES times.

    A window that measured wrong looks like one or two of those changes, so
    they have to be there whichever window is left out. When they are not,
    the full analysis decides as with any other jump. Observed: 8 to 18
    changes in three pairs of films, at most one in episodes.
    """
    if result.verdict is not Verdict.PROGRESSIVE:
        return False
    ordered = sorted(result.segments, key=lambda s: s["StartSec"])
    windows = [s for s in ordered if s["Reliable"]]

    def scenes(segments):
        return sum(change >= SCENE_JUMP_MS for change in _changes(segments))

    return all(
        scenes(windows[:i] + windows[i + 1:]) >= MIN_VERSION_CHANGES
        for i in range(len(windows))
    )


async def _check_edge_probes(ref_sample, dub_sample, result: AnalysisResult) -> None:
    """Adds to result.unmatched_edges an intro or ending that differs but
    left the edge window still matching: shorter than a window, or with
    the same content right after it. The outermost stretch is probed at
    the edge window's delay (see localization.edge_matches).

    Not for a frame-rate conversion (the windows' delays then include the
    speed difference) nor without a verdict to cover.
    """
    if result.verdict in (Verdict.UNRELATED, Verdict.DRIFT):
        return
    ordered = sorted(result.segments, key=lambda s: s["StartSec"])
    if not ordered:
        return
    files = _Files(ref_sample, dub_sample)
    flagged = {edge["edge"] for edge in result.unmatched_edges}
    for name, window in (("start", ordered[0]), ("end", ordered[-1])):
        if name in flagged or not window["Reliable"]:
            continue
        matches, (start, end) = await edge_matches(files, name, window["Delay"])
        if not matches:
            result.unmatched_edges.append({"edge": name, "start_sec": start, "end_sec": end})
    result.unmatched_edges.sort(key=lambda edge: edge["edge"] != "start")


def _applied_delays(result: AnalysisResult) -> tuple[float, float, float] | None:
    """(start delay, end delay, ratio) once every correction is applied:
    the delays at the first and last moment of the dub, on its corrected
    time scale (see localization._Files). None when there is no correction
    to apply (unrelated, not constant) or what is left after a conversion
    is unknown.
    """
    if result.verdict is Verdict.CONSTANT:
        return result.median_delay_ms, result.median_delay_ms, 1.0
    progressive = result.progressive
    if result.verdict is Verdict.PROGRESSIVE:
        return (
            progressive["start_delay_ms"],
            progressive["start_delay_ms"] + progressive["total_jump_ms"], 1.0,
        )
    if result.verdict is Verdict.DRIFT and result.drift is not None:
        ratio = result.drift["ratio"]
        if progressive is not None:
            return (
                progressive["start_delay_ms"],
                progressive["start_delay_ms"] + progressive["total_jump_ms"], ratio,
            )
        if "delay_after_tempo_ms" in result.drift:
            delay = result.drift["delay_after_tempo_ms"]
            return delay, delay, ratio
    return None


def _held_stretches(
    files: _Files, result: AnalysisResult, start_delay: float,
) -> list[tuple[float, float, float]]:
    """(first_sec, last_sec, delay_ms) in the reference of what both files
    have at each delay, in order: from where one jump can end, the pause it
    inserts included, to where the next can start. A jump that was not
    located only has its window bracket. One that leaves nothing in between
    is still there, with its last before its first."""
    steps = []
    if result.verdict is not Verdict.CONSTANT and result.progressive is not None:
        steps = result.progressive["steps"]
    stretches = []
    first, delay = 0.0, start_delay
    for step in [*steps, None]:
        begin, finish = _common_span(files, delay)
        if step is None:
            stretches.append((max(first, begin), finish, delay))
            break
        if "span_ref_sec" in step:
            low, high = step["span_ref_sec"]
        else:
            low, high = step["before_time_sec"], step["after_time_sec"]
        stretches.append((max(first, begin), min(low, finish), delay))
        first = high + max(step["jump_ms"], 0) / 1000
        delay += step["jump_ms"]
    return stretches


async def _check_uncovered(
    ref_sample, dub_sample, result: AnalysisResult, should_stop=None,
) -> None:
    """Fills result.uncovered, result.leftover and result.silent_dub (see
    localization.uncovered_sound, leftover_sound and silent_dub_sound)."""
    delays = _applied_delays(result)
    if delays is None:
        return
    start_delay, end_delay, ratio = delays
    files = _Files(ref_sample, dub_sample, ratio)
    result.uncovered = uncovered_sound(files, start_delay, end_delay)
    result.leftover = leftover_sound(files, start_delay, end_delay)
    result.silent_dub = await silent_dub_sound(
        files, _held_stretches(files, result, start_delay), should_stop
    )
    # The sweep sees a long silence too, as content that differs, up to a
    # probe further on either side. One note is enough.
    result.differing = [
        stretch for stretch in result.differing if not any(
            silent["start_sec"] - PROBE_SEC <= stretch["start_sec"]
            and stretch["end_sec"] <= silent["end_sec"] + PROBE_SEC
            for silent in result.silent_dub
        )
    ]


async def _drop_explained_edges(ref_sample, dub_sample, result: AnalysisResult) -> None:
    """Leaves out of result.unmatched_edges an intro or ending the dub just
    does not have. Its window measured nothing because the dub is not there
    for most of it, which result.uncovered already tells; "does not match"
    would suggest the dub has a different one.

    Only when the content does match right where the dub starts (or ends),
    as far as that window reaches: a logo the dub lacks followed by an intro
    that differs still gets both notes.
    """
    lacking = {stretch["edge"] for stretch in result.uncovered}
    delays = _applied_delays(result)
    if delays is None or not any(edge["edge"] in lacking for edge in result.unmatched_edges):
        return
    start_delay, end_delay, ratio = delays
    files = _Files(ref_sample, dub_sample, ratio)
    kept = []
    for edge in result.unmatched_edges:
        name = edge["edge"]
        if name in lacking:
            delay = start_delay if name == "start" else end_delay
            matches, (start, end) = await edge_matches(files, name, delay)
            reached = end >= edge["end_sec"] if name == "start" else start <= edge["start_sec"]
            if matches and reached:
                continue
        kept.append(edge)
    result.unmatched_edges = kept


# Messages for each stage after the windows (see on_stage in analyze()).
STAGE_SPEED = "Checking for a frame-rate conversion..."
STAGE_JUMPS = "Locating the jumps..."
STAGE_CONTENT = "Checking the intro, the ending and the content..."


def _stage(on_stage, text: str) -> None:
    if on_stage is not None:
        on_stage(text)


async def _check_differing(ref_sample, dub_sample, result: AnalysisResult, should_stop=None):
    """Fills result.differing and result.shifted for a constant delay,
    leaving out what an intro or ending note already covers."""
    if result.verdict is not Verdict.CONSTANT:
        return
    files = _Files(ref_sample, dub_sample)
    noted = [(edge["start_sec"], edge["end_sec"]) for edge in result.unmatched_edges]

    def covered(start, end):
        return any(start < noted_end and noted_start < end for noted_start, noted_end in noted)

    differing, shifted = await sweep_content(files, result.median_delay_ms, should_stop)
    result.differing = [
        {"start_sec": start, "end_sec": end}
        for start, end in differing if not covered(start, end)
    ]
    result.shifted = [
        {"start_sec": start, "end_sec": end, "off_ms": round(off_ms)}
        for start, end, off_ms in shifted if not covered(start, end)
    ]


async def _check_pitch(ref_sample, dub_sample, result: AnalysisResult, should_stop=None):
    """Adds "pitch" to result.drift: which filter corrects the speed depends
    on whether the pitch moved with it."""
    if result.verdict is not Verdict.DRIFT:
        return
    ratio = result.drift["ratio"]
    if abs(ratio - 1) >= MIN_SPEED_DIFFERENCE:
        result.drift["pitch"] = await pitch_change(
            ref_sample, dub_sample, result.segments, ratio, should_stop
        )


async def _check_jumps(ref_sample, dub_sample, result: AnalysisResult, should_stop=None):
    """Whether the jumps of a progressive delay explain the whole file:
    fills result.differing and result.jumps_doubt.

    Between two cuts of a film there can be more changes than windows, and
    those with no window between them come out as one jump in the wrong
    place. Probing the file for them is only worth its time when a jump is
    as long as a scene; jumps that contradict each other cost nothing to see.
    """
    if result.verdict is not Verdict.PROGRESSIVE:
        return
    steps = result.progressive["steps"]
    if any("dub_sec" not in step for step in steps):
        return
    if jumps_out_of_order(steps):
        result.jumps_doubt = "two of the jumps contradict each other, so at least one is wrong"
    if max(abs(step["jump_ms"]) for step in steps) < SCENE_JUMP_MS:
        return

    files = _Files(ref_sample, dub_sample)
    noted = [(edge["start_sec"], edge["end_sec"]) for edge in result.unmatched_edges]
    stretches, probed_sec = await sweep_between_jumps(files, result.progressive, should_stop)
    result.differing = [
        {"start_sec": start, "end_sec": end} for start, end in stretches
        if not any(start < noted_end and noted_start < end for noted_start, noted_end in noted)
    ]
    differing_sec = sum(s["end_sec"] - s["start_sec"] for s in result.differing)
    if result.jumps_doubt is None and differing_sec > MAX_UNEXPLAINED * probed_sec:
        result.jumps_doubt = (
            f"{differing_sec / probed_sec:.0%} of the reference still does not match with "
            "the jumps fixed, so some are missing or wrong"
        )


async def _settle_conversion(ref_sample, dub_sample, segments, speed, should_stop=None) -> None:
    """Sets speed["settled"] when the windows alone do not make clear which of
    two conversions 0.1% apart it is. Pauses inserted at a regular pace add up
    to nearly that much (six of 375 ms in 43 minutes, on a real dub), and the
    wrong one is seconds off by the end of an episode.
    """
    if speed.get("label") is None:
        return
    near = _near_conversions(speed["ratio"])
    windows = [s for s in segments if s["Score"] >= get_config().confidence_threshold]
    if len(near) != 2 or len(windows) < 2:
        return
    tolerance_ms = get_config().drift_tolerance["poor"]
    uneven = sorted(_unevenness(_without_speed(windows, r), tolerance_ms)[0] for r in near)
    if uneven[0] <= CLEAR_UNEVENNESS * uneven[1]:
        return
    speed["settled"] = await settle_ratio(ref_sample, dub_sample, windows, *near, should_stop)


async def measure(
    ref_sample: Path,
    dub_sample: Path,
    on_window: Callable[[int, int, dict], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> tuple[list[dict], dict]:
    """Checks for a frame-rate conversion, then measures the windows with it
    applied. Returns (segments, speed) for evaluate().
    """
    _stage(on_stage, STAGE_SPEED)
    speed = await detect_speed_ratio(ref_sample, dub_sample, should_stop=should_stop)
    segments = await segment_delays(
        ref_sample, dub_sample, on_window=on_window, should_stop=should_stop,
        speed_ratio=speed["ratio"],
    )
    await _settle_conversion(ref_sample, dub_sample, segments, speed, should_stop)
    return segments, speed


def _set_steps(result: AnalysisResult, steps: list[dict]) -> None:
    """Puts the located jumps in the result. None is left when the delay the
    windows saw always came back to where it was: those windows are off, and
    the delay does not jump."""
    if steps:
        result.progressive["steps"] = steps
        result.progressive["total_jump_ms"] = sum(step["jump_ms"] for step in steps)
        return
    if result.verdict is Verdict.DRIFT:
        result.drift["delay_after_tempo_ms"] = int(round(result.progressive["start_delay_ms"]))
    else:
        result.verdict = Verdict.NOT_CONSTANT
    result.progressive = None


async def run(
    ref_sample: Path,
    dub_sample: Path,
    on_window: Callable[[int, int, dict], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_stage: Callable[[str], None] | None = None,
    versions_detail: bool = False,
    measured: tuple[list[dict], dict] | None = None,
) -> AnalysisResult:
    """measure(), evaluate(), and for a progressive delay, where each jump
    happens (see localization.locate_steps), on already extracted samples.
    Then the intro, the ending and, for a constant delay or one that jumps
    by whole scenes, the whole file are checked for content that differs.

    Two versions of a film are done by hand, and everything after the
    windows is what takes the time (over 4 of the 5 minutes on a film of
    three hours). So when the windows tell (see two_versions) it stops there,
    unless versions_detail is set. measured is what measure() gave before for
    the same files, so going on from there does not repeat it.
    """
    segments, speed = measured or await measure(
        ref_sample, dub_sample, on_window=on_window, should_stop=should_stop,
        on_stage=on_stage,
    )
    result = evaluate(segments, speed)
    if not versions_detail and two_versions(result):
        result.at_a_glance = True
        return result
    if result.verdict is Verdict.PROGRESSIVE:
        # Dialogue can put a window off by as much as a small jump.
        try:
            rechecked = await recheck_windows(
                ref_sample, dub_sample, result.segments, result.progressive, should_stop
            )
            if rechecked is not None:
                result = evaluate(rechecked, speed)
        except AudioProcessingError as e:
            logging.error(f"Could not check the doubtful windows: {e}")
    if result.progressive is not None and result.verdict in (Verdict.PROGRESSIVE, Verdict.DRIFT):
        # Jumps on top of a frame-rate conversion are located on the dub
        # with its tempo corrected.
        ratio = result.drift["ratio"] if result.verdict is Verdict.DRIFT else 1.0
        _stage(on_stage, STAGE_JUMPS)
        try:
            steps = await locate_steps(
                ref_sample, dub_sample, result.progressive, should_stop=should_stop,
                ratio=ratio,
            )
            _set_steps(result, steps)
            files = _Files(ref_sample, dub_sample, ratio)
            for i, step in enumerate(steps):
                step["patch"] = needs_patch(files, step)
                unsure = await unsure_stretch(files, steps, i, should_stop)
                if unsure is not None:
                    step["unsure_ref_sec"] = unsure
            if any(step["patch"] for step in steps):
                # What is done by hand, scene by scene, is put where it cuts
                # no word; delay-sync looks for the quiet by itself.
                for step in steps:
                    moved = quiet_point(files, step) - step["ref_sec"]
                    step["ref_sec"] += moved
                    step["dub_sec"] += moved
                for i, step in enumerate(steps):
                    step["beside"] = sound_beside(files, steps, i) if step["patch"] else []
        except AudioProcessingError as e:
            # The verdict stands without the exact points; the steps keep
            # their window brackets.
            logging.error(f"Could not locate the jumps: {e}")
    if result.verdict not in (Verdict.UNRELATED, Verdict.DRIFT):
        _stage(on_stage, STAGE_CONTENT)
    try:
        await _check_pitch(ref_sample, dub_sample, result, should_stop)
        await _check_edge_probes(ref_sample, dub_sample, result)
        await _check_differing(ref_sample, dub_sample, result, should_stop)
        await _check_jumps(ref_sample, dub_sample, result, should_stop)
        await _check_uncovered(ref_sample, dub_sample, result, should_stop)
        await _drop_explained_edges(ref_sample, dub_sample, result)
    except AudioProcessingError as e:
        logging.error(f"Could not check the intro, the ending or the content: {e}")
    try:
        result.ref_length_sec = sample_length_sec(ref_sample)
    except AudioProcessingError as e:
        logging.error(f"Could not measure the reference: {e}")
    return result


async def analyze(
    ref_file: FileInfo,
    dub_file: FileInfo,
    on_window: Callable[[int, int, dict], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    keep_samples: bool = False,
    on_stage: Callable[[str], None] | None = None,
    versions_detail: bool = False,
    measured: tuple[list[dict], dict] | None = None,
) -> AnalysisResult:
    """Runs the whole pipeline for two files already validated by check_file.
    Requires utils.initialize() to have been called once beforehand.

    on_window(index, total, segment) is called after each window finishes,
    from the event loop's thread. on_stage(message) is called, from the same
    thread, when a stage without windows starts (the frame-rate check before
    them; locating the jumps and checking the content after them), so a
    caller can show it is still working.

    should_stop() is polled while extracting audio and before each window,
    possibly from other threads; once it returns True the analysis ends with
    AnalysisCancelled.

    versions_detail and measured are those of run().

    With keep_cache off the samples are deleted before returning. A caller
    that still needs them afterwards (to show the audio) passes
    keep_samples=True and deletes result.ref_sample/dub_sample itself when
    done; they are still deleted here if the analysis does not complete.
    """
    completed = False
    try:
        ref_sample, dub_sample = await asyncio.to_thread(
            get_sample_pair, ref_file, dub_file, should_stop
        )
        result = await run(
            ref_sample, dub_sample, on_window=on_window, should_stop=should_stop,
            on_stage=on_stage, versions_detail=versions_detail, measured=measured,
        )
        completed = True
    finally:
        if not get_config().keep_cache and not (completed and keep_samples):
            discard_samples(ref_file.get_sample_path(), dub_file.get_sample_path())

    result.ref_sample, result.dub_sample = ref_sample, dub_sample
    return result
