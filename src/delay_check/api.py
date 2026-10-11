import asyncio
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from delay_check.config import get_config
from delay_check.confidence import aggregate_delay, calculate_confidence
from delay_check.drift import analyze_timebase_drift, detect_progressive_delay
from delay_check.fileinfo import FileInfo
from delay_check.utils import discard_samples, get_sample_pair
from delay_check.windowing import segment_delays


class Verdict(Enum):
    """The single diagnosis an analysis ends in."""
    CONSTANT = "constant"          # one delay holds for the whole file
    DRIFT = "drift"                # the delay changes steadily (speed mismatch)
    PROGRESSIVE = "progressive"    # the delay jumps at specific points
    NOT_CONSTANT = "not_constant"  # a delay exists but part of the file leaves it
    UNRELATED = "unrelated"        # no delay could be established at all


@dataclass
class AnalysisResult:
    """Everything the analysis found, with no presentation attached, so the
    CLI and the GUI can each render the same outcome their own way.
    """
    segments: list[dict]
    median_delay_ms: int | None = None
    correlated_delays: list[int] = field(default_factory=list)
    drift: dict | None = None
    progressive: dict | None = None
    confidence_percent: float | None = None
    out_of_sync: list[dict] = field(default_factory=list)
    # The extracted audio the windows were read from; set by analyze().
    ref_sample: Path | None = None
    dub_sample: Path | None = None

    @property
    def is_constant(self) -> bool:
        return (
            self.confidence_percent is not None
            and self.confidence_percent >= get_config().constant_confidence_percent
        )

    @property
    def delay_ms(self) -> int | None:
        """The delay to apply, or None when no single constant delay is
        trustworthy (unrelated audio, drift, progressive jumps, edits).
        """
        return self.median_delay_ms if self.is_constant else None

    @property
    def verdict(self) -> Verdict:
        """The one place that decides the diagnosis; the CLI and the GUI only
        render it. Order matters: a delay trusted as constant is the whole
        answer even if drift or jumps were also fitted, and drift is checked
        before progressive.
        """
        if self.is_constant:
            return Verdict.CONSTANT
        if self.drift is not None:
            return Verdict.DRIFT
        if self.progressive is not None:
            return Verdict.PROGRESSIVE
        if self.median_delay_ms is None:
            return Verdict.UNRELATED
        return Verdict.NOT_CONSTANT


def evaluate(segment_results: list[dict]) -> AnalysisResult:
    median_delay_ms, correlated_delays = aggregate_delay(segment_results)

    result = AnalysisResult(
        segments=segment_results,
        median_delay_ms=median_delay_ms,
        correlated_delays=correlated_delays,
        drift=analyze_timebase_drift(segment_results),
        progressive=detect_progressive_delay(segment_results),
    )

    if median_delay_ms is not None:
        all_delays = [segment["Delay"] for segment in segment_results]
        result.confidence_percent, result.out_of_sync = calculate_confidence(
            all_delays, anchor=median_delay_ms
        )

    return result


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
        segment_results = await segment_delays(
            ref_sample, dub_sample, on_window=on_window, should_stop=should_stop
        )
        completed = True
    finally:
        if not get_config().keep_cache and not (completed and keep_samples):
            discard_samples(ref_file.get_sample_path(), dub_file.get_sample_path())

    result = evaluate(segment_results)
    result.ref_sample, result.dub_sample = ref_sample, dub_sample
    return result
