import pytest

from delay_check import api
from delay_check.api import AnalysisResult, Verdict, evaluate
from delay_check.config import get_config
from delay_check.utils import AudioProcessingError


_SEGMENTS = [
    {"Delay": 5000, "Score": 90.0, "StartSec": 0.0, "EndSec": 60.0},
    {"Delay": 5000, "Score": 90.0, "StartSec": 60.0, "EndSec": 120.0},
]


def _patch_evaluate(monkeypatch, *, median_delay_ms, confidence=(100.0, [])):
    calls = {"confidence": 0}

    def fake_confidence(delays, anchor=None):
        calls["confidence"] += 1
        return confidence

    monkeypatch.setattr(
        api, "aggregate_delay", lambda segment_results: (median_delay_ms, [])
    )
    monkeypatch.setattr(api, "analyze_timebase_drift", lambda segment_results: None)
    monkeypatch.setattr(api, "detect_progressive_delay", lambda segment_results: None)
    monkeypatch.setattr(api, "calculate_confidence", fake_confidence)
    return calls


class TestEvaluate:
    def test_high_confidence_exposes_the_delay(self, monkeypatch):
        _patch_evaluate(monkeypatch, median_delay_ms=5000, confidence=(100.0, []))

        result = evaluate(_SEGMENTS)

        assert result.is_constant
        assert result.delay_ms == 5000
        assert result.segments == _SEGMENTS

    def test_low_confidence_keeps_the_median_but_hides_the_delay(self, monkeypatch):
        out_of_sync = [{"segment_index": 2, "delay_found": 9000, "drift_amount": 4000}]
        _patch_evaluate(monkeypatch, median_delay_ms=5000, confidence=(40.0, out_of_sync))

        result = evaluate(_SEGMENTS)

        assert not result.is_constant
        assert result.delay_ms is None
        assert result.median_delay_ms == 5000
        assert result.confidence_percent == 40.0
        assert result.out_of_sync == out_of_sync

    def test_no_median_skips_the_confidence_step(self, monkeypatch):
        calls = _patch_evaluate(monkeypatch, median_delay_ms=None)

        result = evaluate(_SEGMENTS)

        assert calls["confidence"] == 0
        assert result.confidence_percent is None
        assert not result.is_constant
        assert result.delay_ms is None

    def test_confidence_threshold_is_inclusive(self):
        at_threshold = AnalysisResult(
            segments=[], median_delay_ms=120,
            confidence_percent=get_config().constant_confidence_percent,
        )
        assert at_threshold.delay_ms == 120


class TestVerdict:
    """The precedence both front ends rely on."""

    _DRIFT = {"percent": 4.27}
    _PROGRESSIVE = {"steps": []}

    def test_trusted_delay_is_constant_even_with_other_findings(self):
        result = AnalysisResult(
            segments=[], median_delay_ms=120, confidence_percent=100.0,
            drift=self._DRIFT, progressive=self._PROGRESSIVE,
        )
        assert result.verdict is Verdict.CONSTANT

    def test_drift_wins_over_progressive(self):
        result = AnalysisResult(
            segments=[], drift=self._DRIFT, progressive=self._PROGRESSIVE,
        )
        assert result.verdict is Verdict.DRIFT

    def test_drift_with_an_untrusted_delay(self):
        result = AnalysisResult(
            segments=[], median_delay_ms=120, confidence_percent=40.0, drift=self._DRIFT,
        )
        assert result.verdict is Verdict.DRIFT

    def test_progressive(self):
        result = AnalysisResult(segments=[], progressive=self._PROGRESSIVE)
        assert result.verdict is Verdict.PROGRESSIVE

    def test_untrusted_delay_with_no_pattern_is_not_constant(self):
        result = AnalysisResult(segments=[], median_delay_ms=120, confidence_percent=40.0)
        assert result.verdict is Verdict.NOT_CONSTANT

    def test_nothing_found_is_unrelated(self):
        assert AnalysisResult(segments=[]).verdict is Verdict.UNRELATED


class TestAnalyze:
    @pytest.mark.asyncio
    async def test_runs_samples_then_windows_and_forwards_the_callbacks(self, monkeypatch):
        seen = {}

        def fake_sample_pair(ref_file, dub_file, should_stop=None):
            seen["sample_should_stop"] = should_stop
            return f"{ref_file}.wav", f"{dub_file}.wav"

        async def fake_segment_delays(
            ref_sample, dub_sample, max_sec=None, on_window=None, should_stop=None
        ):
            seen["samples"] = (ref_sample, dub_sample)
            seen["on_window"] = on_window
            seen["window_should_stop"] = should_stop
            return _SEGMENTS

        monkeypatch.setattr(api, "get_sample_pair", fake_sample_pair)
        monkeypatch.setattr(api, "segment_delays", fake_segment_delays)
        _patch_evaluate(monkeypatch, median_delay_ms=5000)

        def on_window(index, total, segment):
            pass

        def should_stop():
            return False

        result = await api.analyze("ref", "dub", on_window=on_window, should_stop=should_stop)

        assert seen["samples"] == ("ref.wav", "dub.wav")
        assert seen["on_window"] is on_window
        assert seen["sample_should_stop"] is should_stop
        assert seen["window_should_stop"] is should_stop
        assert result.delay_ms == 5000
        assert (result.ref_sample, result.dub_sample) == ("ref.wav", "dub.wav")


class _KeepCacheOff:
    keep_cache = False


class _Source:
    def __init__(self, name):
        self._name = name

    def get_sample_path(self):
        return self._name


class TestAnalyzeSampleCleanup:
    """With keep_cache off, who deletes the samples and when."""

    def _patch(self, monkeypatch, *, fail=False):
        discarded = []

        async def fake_segment_delays(ref_sample, dub_sample, **kwargs):
            if fail:
                raise AudioProcessingError("boom")
            return _SEGMENTS

        monkeypatch.setattr(api, "get_config", lambda: _KeepCacheOff())
        monkeypatch.setattr(
            api, "get_sample_pair",
            lambda ref, dub, should_stop=None: (ref.get_sample_path(), dub.get_sample_path()),
        )
        monkeypatch.setattr(api, "segment_delays", fake_segment_delays)
        monkeypatch.setattr(api, "discard_samples", lambda *paths: discarded.extend(paths))
        monkeypatch.setattr(api, "evaluate", lambda segments: AnalysisResult(segments=segments))
        return discarded

    @pytest.mark.asyncio
    async def test_deleted_before_returning_by_default(self, monkeypatch):
        discarded = self._patch(monkeypatch)

        await api.analyze(_Source("ref.wav"), _Source("dub.wav"))

        assert discarded == ["ref.wav", "dub.wav"]

    @pytest.mark.asyncio
    async def test_left_for_the_caller_with_keep_samples(self, monkeypatch):
        discarded = self._patch(monkeypatch)

        result = await api.analyze(_Source("ref.wav"), _Source("dub.wav"), keep_samples=True)

        assert discarded == []
        assert (result.ref_sample, result.dub_sample) == ("ref.wav", "dub.wav")

    @pytest.mark.asyncio
    async def test_keep_samples_does_not_apply_to_a_failed_analysis(self, monkeypatch):
        discarded = self._patch(monkeypatch, fail=True)

        with pytest.raises(AudioProcessingError):
            await api.analyze(_Source("ref.wav"), _Source("dub.wav"), keep_samples=True)

        assert discarded == ["ref.wav", "dub.wav"]
