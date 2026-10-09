import asyncio
from dataclasses import dataclass, field
from typing import Callable

from delay_check.config import get_config
from delay_check.confidence import aggregate_delay, calculate_confidence
from delay_check.drift import analyze_timebase_drift, detect_progressive_delay
from delay_check.fileinfo import FileInfo
from delay_check.utils import discard_samples, get_samples
from delay_check.windowing import segment_delays


# Confidence (see calculate_confidence) at or above which the median delay is
# reported as a single constant offset that can be applied to the whole file.
CONSTANT_CONFIDENCE_PERCENT = 95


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

    @property
    def is_constant(self) -> bool:
        return (
            self.confidence_percent is not None
            and self.confidence_percent >= CONSTANT_CONFIDENCE_PERCENT
        )

    @property
    def delay_ms(self) -> int | None:
        """The delay to apply, or None when no single constant delay is
        trustworthy (unrelated audio, drift, progressive jumps, edits).
        """
        return self.median_delay_ms if self.is_constant else None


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
) -> AnalysisResult:
    """Runs the whole pipeline for two files already validated by check_file.
    Requires utils.initialize() to have been called once beforehand.

    on_window(index, total, segment) is called after each window finishes,
    from the event loop's thread.
    """
    ref_sample = await asyncio.to_thread(get_samples, ref_file)
    dub_sample = await asyncio.to_thread(get_samples, dub_file)

    try:
        segment_results = await segment_delays(ref_sample, dub_sample, on_window=on_window)
    finally:
        if not get_config().keep_cache:
            discard_samples(ref_sample, dub_sample)

    return evaluate(segment_results)
