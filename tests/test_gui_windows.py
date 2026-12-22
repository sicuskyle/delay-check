import numpy as np
import pytest
import soundfile as sf

from delay_check.api import AnalysisResult, Verdict
from delay_check.config import get_config
from delay_check.gui.windows import (
    WHOLE_COLUMNS, WINDOW_COLUMNS, dub_shift_sec, load_comparison, load_envelope,
    whole_audio_row, window_rows,
)
from delay_check.utils import AudioProcessingError


def _segment(start_sec=10.0, length_sec=2.0, delay=500, score=90.0, **extra):
    return {
        "Start": "00:00:10.000", "End": "00:00:12.000",
        "StartSec": start_sec, "EndSec": start_sec + length_sec,
        "Delay": delay, "Score": score, **extra,
    }


class TestWindowRows:
    """windows.py imports no Qt or pyqtgraph, so neither does this test."""

    def test_one_row_per_window_with_a_cell_per_column(self):
        result = AnalysisResult(segments=[_segment(), _segment(delay=-40)])

        rows = window_rows(result)

        assert [row[0] for row in rows] == ["1", "2"]
        assert all(len(row) == len(WINDOW_COLUMNS) for row in rows)
        assert rows[0][1:5] == ["00:00:10.000", "00:00:12.000", "500 ms", "90.0%"]
        assert rows[1][3] == "-40 ms"

    def test_correlated_follows_the_score_threshold(self):
        threshold = get_config().confidence_threshold
        result = AnalysisResult(segments=[
            _segment(score=threshold), _segment(score=threshold - 0.1),
        ])

        assert [row[5] for row in window_rows(result)] == ["Yes", "No"]

    def test_correlated_follows_the_reliable_flag_when_evaluated(self):
        threshold = get_config().confidence_threshold
        result = AnalysisResult(segments=[
            _segment(score=threshold - 5, Reliable=True),
            _segment(score=threshold + 5, Reliable=False),
        ])

        assert [row[5] for row in window_rows(result)] == ["Yes", "No"]

    def test_retried_is_marked_only_when_it_happened(self):
        result = AnalysisResult(segments=[
            _segment(Retried=True), _segment(Retried=False), _segment(),
        ])

        assert [row[6] for row in window_rows(result)] == ["Yes", "", ""]


class TestWholeAudioRow:
    def test_spans_from_zero_to_the_end_of_the_last_window(self):
        result = AnalysisResult(segments=[_segment(start_sec=10.0), _segment(start_sec=70.0)])

        row = whole_audio_row(result)

        assert len(row) == len(WHOLE_COLUMNS)
        assert row[:2] == ["00:00:00.000", "00:01:12.000"]

    def test_constant_delay_is_shown_with_its_confidence(self):
        result = AnalysisResult(
            segments=[_segment(), _segment()], verdict=Verdict.CONSTANT,
            median_delay_ms=1666, correlated_delays=[1666, 1666], confidence_percent=100.0,
        )

        assert whole_audio_row(result)[2:] == ["1666 ms", "100.0%", "2/2"]

    def test_untrusted_delay_is_not_shown_as_the_delay(self):
        result = AnalysisResult(
            segments=[_segment(), _segment()], median_delay_ms=1666,
            correlated_delays=[1666], confidence_percent=40.0,
        )

        assert whole_audio_row(result)[2:] == ["Not constant", "40.0%", "1/2"]

    def test_nothing_found(self):
        result = AnalysisResult(segments=[_segment()])

        assert whole_audio_row(result)[2:] == ["Not constant", "-", "0/1"]


class TestDubShift:
    def test_as_is_does_not_move_the_dub(self):
        assert dub_shift_sec(_segment(delay=1666), aligned=False) == 0.0

    def test_aligned_moves_it_by_the_window_delay(self):
        assert dub_shift_sec(_segment(delay=1666), aligned=True) == 1.666
        assert dub_shift_sec(_segment(delay=-250), aligned=True) == -0.25


@pytest.fixture
def samples(tmp_path):
    """A reference with a click at 11.0 s and a dub with the same click at
    10.5 s: the reference at t matches the dub at t - 0.5, i.e. +500 ms.
    """
    rate = get_config().sample_rate

    def write(name, click_sec):
        audio = np.zeros(20 * rate, dtype="float32")
        audio[int(click_sec * rate)] = 1.0
        path = tmp_path / name
        sf.write(path, audio, rate, subtype="PCM_16")
        return path

    return AnalysisResult(
        segments=[], ref_sample=write("ref.wav", 11.0), dub_sample=write("dub.wav", 10.5),
    )


def _click_time(times, audio):
    return float(times[int(np.argmax(np.abs(audio)))])


class TestLoadComparison:
    def test_as_is_shows_each_file_at_its_own_time(self, samples):
        comparison = load_comparison(samples, _segment(delay=500), aligned=False)

        assert comparison.ref_time[0] == 10.0
        assert comparison.dub_time[0] == 10.0
        assert _click_time(comparison.ref_time, comparison.ref_audio) == pytest.approx(11.0)
        assert _click_time(comparison.dub_time, comparison.dub_audio) == pytest.approx(10.5)

    def test_aligned_puts_matching_audio_at_the_same_time(self, samples):
        comparison = load_comparison(samples, _segment(delay=500), aligned=True)

        assert _click_time(comparison.ref_time, comparison.ref_audio) == pytest.approx(11.0)
        assert _click_time(comparison.dub_time, comparison.dub_audio) == pytest.approx(11.0)
        assert len(comparison.dub_audio) == len(comparison.ref_audio)

    def test_aligned_near_the_start_shows_only_the_dub_that_exists(self, samples):
        # Shifted by +500 ms, the dub for [0, 2] would start at -0.5 s.
        comparison = load_comparison(
            samples, _segment(start_sec=0.0, delay=500), aligned=True
        )

        assert comparison.dub_time[0] == pytest.approx(0.5)
        assert comparison.dub_time[-1] < 2.0
        assert len(comparison.dub_audio) == pytest.approx(1.5 * get_config().sample_rate, abs=1)

    def test_missing_sample_raises(self, samples, tmp_path):
        samples.dub_sample = tmp_path / "cleared.wav"

        with pytest.raises(AudioProcessingError):
            load_comparison(samples, _segment(), aligned=False)


class TestLoadEnvelope:
    def test_keeps_each_peak_at_its_time(self, samples):
        # The reference fixture is 20 s of silence with a click at 11.0 s.
        times, peaks = load_envelope(samples.ref_sample, bins=200)

        assert len(times) == len(peaks) == 400
        assert times[0] == 0.0
        assert times[-1] < 20.0
        assert peaks.max() == pytest.approx(1.0, abs=1e-3)
        assert float(times[int(np.argmax(peaks))]) == pytest.approx(11.0, abs=0.1)
        assert peaks.min() == 0.0

    def test_length_that_does_not_divide_into_bins(self, tmp_path):
        rate = get_config().sample_rate
        path = tmp_path / "odd.wav"
        audio = np.full(rate + 7, 0.5, dtype="float32")
        sf.write(path, audio, rate, subtype="PCM_16")

        times, peaks = load_envelope(path, bins=10)

        assert times[-1] < (rate + 7) / rate
        assert peaks == pytest.approx(0.5, abs=1e-3)

    def test_stops_when_asked(self, samples):
        assert load_envelope(samples.ref_sample, should_stop=lambda: True) is None

    def test_missing_sample_raises(self, tmp_path):
        with pytest.raises(AudioProcessingError):
            load_envelope(tmp_path / "cleared.wav")
