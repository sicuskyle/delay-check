import pytest

from delay_check import api
from delay_check.api import AnalysisResult, evaluate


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
            confidence_percent=api.CONSTANT_CONFIDENCE_PERCENT,
        )
        assert at_threshold.delay_ms == 120


class TestAnalyze:
    @pytest.mark.asyncio
    async def test_runs_samples_then_windows_and_forwards_the_callback(self, monkeypatch):
        seen = {}

        async def fake_segment_delays(ref_sample, dub_sample, max_sec=None, on_window=None):
            seen["samples"] = (ref_sample, dub_sample)
            seen["on_window"] = on_window
            return _SEGMENTS

        monkeypatch.setattr(api, "get_samples", lambda file_info: f"{file_info}.wav")
        monkeypatch.setattr(api, "segment_delays", fake_segment_delays)
        _patch_evaluate(monkeypatch, median_delay_ms=5000)

        def on_window(index, total, segment):
            pass

        result = await api.analyze("ref", "dub", on_window=on_window)

        assert seen["samples"] == ("ref.wav", "dub.wav")
        assert seen["on_window"] is on_window
        assert result.delay_ms == 5000
