import pytest

import threading
from pathlib import Path

from delay_check import utils
from delay_check.commons import AnalysisCancelled
from delay_check.utils import (
    ms_to_timestamp, ms_to_seconds, sec_to_ms, get_audio_tracks, AudioProcessingError
)


class _FakeFileInfo:
    name = "fake.mkv"
    type = "Reference"


_TRACKS = [
    {"title": "", "language": "English", "acodec": "AC-3", "channels": "6 channels",
     "bitrate": "", "samplerate": "48.0 kHz", "duration": ""},
    {"title": "", "language": "Spanish", "acodec": "AAC", "channels": "2 channels",
     "bitrate": "", "samplerate": "48.0 kHz", "duration": ""},
]


class TestGetAudioTracksWithTrackNumber:
    """track_number is how non-interactive callers (the GUI) pick a track,
    so it must never fall through to the stdin prompt.
    """

    def _patch(self, monkeypatch):
        monkeypatch.setattr(utils, "list_audio_tracks", lambda file_info: _TRACKS)

        def no_prompt(*args):
            raise AssertionError("stdin prompt must not be used")

        monkeypatch.setattr("builtins.input", no_prompt)

    def test_selects_the_requested_track_without_prompting(self, monkeypatch):
        self._patch(monkeypatch)

        track, ffmpeg_idx, human_idx = get_audio_tracks(_FakeFileInfo(), track_number=2)

        assert track["language"] == "Spanish"
        assert (ffmpeg_idx, human_idx) == (1, 2)

    @pytest.mark.parametrize("track_number", [0, 3])
    def test_out_of_range_track_number_is_rejected(self, monkeypatch, track_number):
        self._patch(monkeypatch)

        with pytest.raises(AudioProcessingError, match="does not exist"):
            get_audio_tracks(_FakeFileInfo(), track_number=track_number)


class TestTimeConversions:
    def test_ms_to_timestamp_positive(self):
        assert ms_to_timestamp(0) == "00:00:00.000"
        assert ms_to_timestamp(1000) == "00:00:01.000"
        assert ms_to_timestamp(60000) == "00:01:00.000"
        assert ms_to_timestamp(3600000) == "01:00:00.000"
        assert ms_to_timestamp(3661000) == "01:01:01.000"
        assert ms_to_timestamp(1500) == "00:00:01.500"
        assert ms_to_timestamp(1234567) == "00:20:34.567"

    def test_ms_to_timestamp_negative(self):
        assert ms_to_timestamp(-1000) == "-00:00:01.000"
        assert ms_to_timestamp(-1500) == "-00:00:01.500"
        assert ms_to_timestamp(-3661000) == "-01:01:01.000"

    def test_ms_to_timestamp_big_values(self):
        assert ms_to_timestamp(90061000) == "25:01:01.000"

    def test_ms_to_seconds(self):
        assert ms_to_seconds(0) == 0.0
        assert ms_to_seconds(1000) == 1.0
        assert ms_to_seconds(1500) == 1.5
        assert ms_to_seconds(100) == 0.1

    def test_sec_to_ms(self):
        assert sec_to_ms(0) == 0
        assert sec_to_ms(1) == 1000
        assert sec_to_ms(1.5) == 1500
        assert sec_to_ms(0.1) == 100

    def test_round_trip(self):
        for val in [0, 1, 100, 1500, 3600000]:
            assert sec_to_ms(ms_to_seconds(val)) == val


class TestClearCache:
    def test_removes_samples_and_reports_count_and_size(self, monkeypatch, tmp_path):
        (tmp_path / "a_sample.wav").write_bytes(b"12345")
        (tmp_path / "b_sample.part.wav").write_bytes(b"123")
        monkeypatch.setattr(utils, "temp_dir", tmp_path)

        assert utils.clear_cache() == (2, 8)
        assert list(tmp_path.iterdir()) == []

    def test_leaves_other_files_alone(self, monkeypatch, tmp_path):
        other = tmp_path / "notes.txt"
        other.write_text("keep me")
        monkeypatch.setattr(utils, "temp_dir", tmp_path)

        assert utils.clear_cache() == (0, 0)
        assert other.exists()


class TestDiscardSamples:
    def test_removes_the_given_samples_and_ignores_missing_ones(self, tmp_path):
        sample = tmp_path / "a_sample.wav"
        sample.write_bytes(b"x")

        utils.discard_samples(sample, tmp_path / "never_created.wav")

        assert not sample.exists()


class TestFormatSize:
    @pytest.mark.parametrize("num_bytes, expected", [
        (0, "0 B"),
        (1023, "1023 B"),
        (1536, "1.5 KB"),
        (5 * 1024 ** 2, "5.0 MB"),
        (3 * 1024 ** 3, "3.0 GB"),
    ])
    def test_picks_the_unit(self, num_bytes, expected):
        assert utils.format_size(num_bytes) == expected


class _SampleSource:
    def __init__(self, sample_path):
        self._sample_path = Path(sample_path)

    def get_sample_path(self):
        return self._sample_path


class TestGetSamplePair:
    def test_extracts_both_at_the_same_time(self, monkeypatch):
        # Each extraction waits for the other to have started: this only
        # finishes if the two really overlap.
        both_started = threading.Barrier(2, timeout=10)

        def fake_get_samples(file_info, should_stop=None):
            both_started.wait()
            return file_info.get_sample_path()

        monkeypatch.setattr(utils, "get_samples", fake_get_samples)

        pair = utils.get_sample_pair(_SampleSource("ref.wav"), _SampleSource("dub.wav"))

        assert pair == (Path("ref.wav"), Path("dub.wav"))

    def test_same_sample_on_both_sides_is_extracted_once(self, monkeypatch):
        calls = []

        def fake_get_samples(file_info, should_stop=None):
            calls.append(file_info)
            return file_info.get_sample_path()

        monkeypatch.setattr(utils, "get_samples", fake_get_samples)

        pair = utils.get_sample_pair(_SampleSource("same.wav"), _SampleSource("same.wav"))

        assert pair == (Path("same.wav"), Path("same.wav"))
        assert len(calls) == 1

    def test_one_failure_stops_the_other_and_is_the_error_raised(self, monkeypatch):
        dub_running = threading.Event()

        def fake_get_samples(file_info, should_stop=None):
            if file_info.get_sample_path().name == "ref.wav":
                dub_running.wait(10)
                raise AudioProcessingError("ref is broken")
            dub_running.set()
            for _ in range(1000):
                if should_stop():
                    raise AnalysisCancelled("stopped")
                threading.Event().wait(0.01)
            raise AssertionError("dub extraction was never told to stop")

        monkeypatch.setattr(utils, "get_samples", fake_get_samples)

        with pytest.raises(AudioProcessingError, match="ref is broken"):
            utils.get_sample_pair(_SampleSource("ref.wav"), _SampleSource("dub.wav"))

    def test_caller_should_stop_reaches_both_extractions(self, monkeypatch):
        def fake_get_samples(file_info, should_stop=None):
            assert should_stop() is True
            raise AnalysisCancelled("stopped")

        monkeypatch.setattr(utils, "get_samples", fake_get_samples)

        with pytest.raises(AnalysisCancelled):
            utils.get_sample_pair(
                _SampleSource("ref.wav"), _SampleSource("dub.wav"), should_stop=lambda: True
            )
