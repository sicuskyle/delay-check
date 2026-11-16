import asyncio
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
    analyze_timebase_drift, detect_progressive_delay, drift_from_fit
)
from delay_check.fileinfo import FileInfo
from delay_check.speed import detect_speed_ratio
from delay_check.utils import discard_samples, get_sample_pair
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
    drift: dict | None = None
    progressive: dict | None = None
    confidence_percent: float | None = None
    out_of_sync: list[dict] = field(default_factory=list)
    # The frame-rate conversion check (see speed.detect_speed_ratio).
    speed: dict | None = None
    # The first and/or last window when they measured nothing while the rest
    # did: the intro or the ending likely differs between the two files.
    unmatched_edges: list[dict] = field(default_factory=list)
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
    the verdict then only covers what is in between.
    """
    if len(segment_results) < MIN_RELIABLE_WINDOWS:
        return []
    ordered = sorted(segment_results, key=lambda s: s["StartSec"])
    edges = []
    for name, edge, neighbour in (("start", ordered[0], ordered[1]), ("end", ordered[-1], ordered[-2])):
        if not edge["Reliable"] and neighbour["Reliable"]:
            edges.append({"edge": name, "start_sec": edge["StartSec"], "end_sec": edge["EndSec"]})
    return edges


def evaluate(segment_results: list[dict], speed: dict | None = None) -> AnalysisResult:
    """The one place that decides the diagnosis; the CLI and the GUI only
    render it. Marks each window's "Reliable" flag as a side effect.

    Order: a frame-rate conversion found up front is the answer; then too
    little evidence means unrelated; then constant, steady drift, jumps, and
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
        result.drift = analyze_timebase_drift(reliable, force=True)
        if result.drift is None:
            # Too few windows to fit a line: describe the conversion that
            # was found; the delay left after it is unknown.
            result.drift = drift_from_fit(1000.0 * (1 - 1 / speed["ratio"]), 0.0, 0.0)
            del result.drift["delay_after_tempo_ms"]
        return result

    if len(reliable) < MIN_RELIABLE_WINDOWS:
        return result

    delays = [s["Delay"] for s in reliable]
    cluster = _largest_agreement_cluster(delays, tolerance["excellent"])
    result.median_delay_ms = int(round(statistics.median(cluster)))
    result.confidence_percent, result.out_of_sync = calculate_confidence(
        delays, anchor=result.median_delay_ms
    )

    coverage = len(reliable) / len(segment_results)
    if (
        not result.out_of_sync
        and coverage >= MIN_CONSTANT_COVERAGE
        and result.confidence_percent >= config.constant_confidence_percent
    ):
        result.verdict = Verdict.CONSTANT
        return result

    result.drift = analyze_timebase_drift(reliable, tolerance["poor"])
    if result.drift is not None:
        result.verdict = Verdict.DRIFT
        return result

    result.progressive = detect_progressive_delay(reliable, tolerance["poor"])
    if result.progressive is not None:
        result.verdict = Verdict.PROGRESSIVE
        return result

    result.verdict = Verdict.NOT_CONSTANT
    return result


async def measure(
    ref_sample: Path,
    dub_sample: Path,
    on_window: Callable[[int, int, dict], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[list[dict], dict]:
    """Checks for a frame-rate conversion, then measures the windows with it
    applied. Returns (segments, speed) for evaluate().
    """
    speed = await detect_speed_ratio(ref_sample, dub_sample, should_stop=should_stop)
    segments = await segment_delays(
        ref_sample, dub_sample, on_window=on_window, should_stop=should_stop,
        speed_ratio=speed["ratio"],
    )
    return segments, speed


async def analyze(
    ref_file: FileInfo,
    dub_file: FileInfo,
    on_window: Callable[[int, int, dict], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    keep_samples: bool = False,
) -> AnalysisResult:
    """Runs the whole pipeline for two files already validated by check_file.
    Requires utils.initialize() to have been called once beforehand.

    on_window(index, total, segment) is called after each window finishes,
    from the event loop's thread.

    should_stop() is polled while extracting audio and before each window,
    possibly from other threads; once it returns True the analysis ends with
    AnalysisCancelled.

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
        segment_results, speed = await measure(
            ref_sample, dub_sample, on_window=on_window, should_stop=should_stop
        )
        completed = True
    finally:
        if not get_config().keep_cache and not (completed and keep_samples):
            discard_samples(ref_file.get_sample_path(), dub_file.get_sample_path())

    result = evaluate(segment_results, speed)
    result.ref_sample, result.dub_sample = ref_sample, dub_sample
    return result
