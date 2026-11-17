import copy
import json

import pytest

from delay_check.config import Config, reload_config
from delay_check.fileinfo import FileInfo


def _write_config(tmp_path, sample_rate, channels=1, codec="pcm_s16le"):
    cfg = copy.deepcopy(Config.DEFAULT_CONFIG)
    cfg["audio_processing"]["sample_rate"] = sample_rate
    cfg["audio_processing"]["channels"] = channels
    cfg["audio_processing"]["codec"] = codec
    path = tmp_path / f"config_{sample_rate}_{channels}_{codec}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    return path


@pytest.fixture(autouse=True)
def _reset_config_singleton():
    yield
    # restore the shipped config.json as the process-wide singleton so
    # other tests aren't affected by the custom configs loaded here.
    reload_config()


class TestGetSamplePathCacheKey:
    def test_different_sample_rate_produces_different_path(self, tmp_path):
        path_a = _write_config(tmp_path, sample_rate=44100)
        path_b = _write_config(tmp_path, sample_rate=48000)
        fi = FileInfo("movie.mkv", "reference", tmp_path)

        reload_config(path_a)
        sample_a = fi.get_sample_path(display_id=0)

        reload_config(path_b)
        sample_b = fi.get_sample_path(display_id=0)

        assert sample_a != sample_b

    def test_different_codec_produces_different_path(self, tmp_path):
        path_a = _write_config(tmp_path, sample_rate=44100, codec="pcm_s16le")
        path_b = _write_config(tmp_path, sample_rate=44100, codec="pcm_s24le")
        fi = FileInfo("movie.mkv", "reference", tmp_path)

        reload_config(path_a)
        sample_a = fi.get_sample_path(display_id=0)

        reload_config(path_b)
        sample_b = fi.get_sample_path(display_id=0)

        assert sample_a != sample_b

    def test_same_config_produces_same_path(self, tmp_path):
        path_a = _write_config(tmp_path, sample_rate=44100)
        fi = FileInfo("movie.mkv", "reference", tmp_path)

        reload_config(path_a)
        first = fi.get_sample_path(display_id=0)
        second = fi.get_sample_path(display_id=0)

        assert first == second

    def test_audio_file_path_also_reflects_config(self, tmp_path):
        path_a = _write_config(tmp_path, sample_rate=44100)
        path_b = _write_config(tmp_path, sample_rate=48000)
        fi = FileInfo("track.wav", "dubbed", tmp_path)

        reload_config(path_a)
        sample_a = fi.get_sample_path()

        reload_config(path_b)
        sample_b = fi.get_sample_path()

        assert sample_a != sample_b


class TestGetSamplePathSourceIdentity:
    def test_same_name_in_different_folders_produces_different_path(self, tmp_path):
        ref_dir, dub_dir, cache = tmp_path / "ref", tmp_path / "dub", tmp_path / "cache"
        for folder in (ref_dir, dub_dir):
            folder.mkdir()
            (folder / "episode.mkv").write_bytes(b"x")

        ref = FileInfo(ref_dir / "episode.mkv", "reference", cache)
        dub = FileInfo(dub_dir / "episode.mkv", "dubbed", cache)

        assert ref.get_sample_path(display_id=1) != dub.get_sample_path(display_id=1)

    def test_same_stem_with_different_extension_produces_different_path(self, tmp_path):
        (tmp_path / "episode.mkv").write_bytes(b"x")
        (tmp_path / "episode.mp4").write_bytes(b"x")

        ref = FileInfo(tmp_path / "episode.mkv", "reference", tmp_path)
        dub = FileInfo(tmp_path / "episode.mp4", "dubbed", tmp_path)

        assert ref.get_sample_path(display_id=1) != dub.get_sample_path(display_id=1)

    def test_replaced_file_produces_different_path(self, tmp_path):
        source = tmp_path / "episode.mkv"
        source.write_bytes(b"first")
        before = FileInfo(source, "dubbed", tmp_path).get_sample_path(display_id=1)

        source.write_bytes(b"second version")
        after = FileInfo(source, "dubbed", tmp_path).get_sample_path(display_id=1)

        assert before != after

    def test_unchanged_file_keeps_its_path(self, tmp_path):
        source = tmp_path / "episode.mkv"
        source.write_bytes(b"x")

        first = FileInfo(source, "dubbed", tmp_path).get_sample_path(display_id=1)
        second = FileInfo(source, "reference", tmp_path).get_sample_path(display_id=1)

        assert first == second
