"""DB-free tests for the ingest input built by src.vision.embed_crops (no CLIP)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from src.vision import embed_crops as ec
from src.utils.config import get_video_root, resolve_video_path, video_path_for_storage


def _write_manifest(crops_dir: Path, video_id: str, video_path: str) -> None:
    d = crops_dir / video_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(
        json.dumps({"video_path": video_path, "fps": 25.0, "frame_w": 640, "frame_h": 480,
                    "n_frames": 250, "duration_sec": 10.0})
    )


class TestBuildVideoInfo:
    def test_reads_manifest(self, tmp_path: Path) -> None:
        root = tmp_path / "videos"
        root.mkdir()
        (root / "a.mp4").write_bytes(b"x")
        crops = tmp_path / "crops"
        _write_manifest(crops, "a", "a.mp4")
        info = ec._build_video_info("a", crops, root)
        assert info["name"] == "a.mp4"
        assert info["file_path"].endswith("a.mp4")
        assert (info["fps"], info["width"], info["height"], info["n_frames"], info["duration_sec"]) == (
            25.0, 640, 480, 250, 10.0)

    def test_missing_video_raises(self, tmp_path: Path) -> None:
        crops = tmp_path / "crops"
        _write_manifest(crops, "a", "nope.mp4")
        with pytest.raises(FileNotFoundError, match="--allow-missing-video"):
            ec._build_video_info("a", crops, tmp_path / "videos")

    def test_missing_video_allowed(self, tmp_path: Path) -> None:
        crops = tmp_path / "crops"
        _write_manifest(crops, "a", "nope.mp4")
        info = ec._build_video_info("a", crops, tmp_path / "videos", allow_missing_video=True)
        assert info["name"] == "nope.mp4" and info["fps"] == 25.0

    def test_no_manifest_warns_and_guesses(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        root = tmp_path / "videos"
        root.mkdir()
        (root / "a.mp4").write_bytes(b"not a video")
        with caplog.at_level(logging.WARNING):
            info = ec._build_video_info("a", tmp_path / "crops", root)
        assert "No manifest.json" in caplog.text
        assert info["name"] == "a.mp4"

    def test_no_manifest_no_video_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            ec._build_video_info("a", tmp_path / "crops", tmp_path / "videos")


class TestTracks:
    def _recs(self) -> list[dict]:
        def r(t: int, f: int, c: str) -> dict:
            return {"track_id": t, "frame_idx": f, "timestamp_sec": f / 10, "class_name": c}
        return [r(2, 30, "car"), r(1, 20, "dog"), r(1, 10, "cat"), r(1, 40, "dog"), r(2, 5, "bus")]

    def test_derive(self) -> None:
        tracks = {t["tracker_id"]: t for t in ec.derive_tracks_from_crops(self._recs())}
        assert tracks[1]["class_name"] == "dog"
        assert (tracks[1]["start_frame"], tracks[1]["end_frame"], tracks[1]["n_detections"]) == (10, 40, 3)
        assert tracks[1]["first_timestamp_sec"] == 1.0 and tracks[1]["last_timestamp_sec"] == 4.0
        # tie (car/bus) -> class seen first in the input order
        assert tracks[2]["class_name"] == "car"

    def test_from_file(self, tmp_path: Path) -> None:
        (tmp_path / "tracks.jsonl").write_text(json.dumps(
            {"track_id": 3, "class_name": "person", "first_frame": 1, "last_frame": 9,
             "first_timestamp_sec": 0.1, "last_timestamp_sec": 0.9, "n_detections": 9}) + "\n")
        (t,) = ec.load_tracks_data(tmp_path, [])
        assert t == {"tracker_id": 3, "class_name": "person", "start_frame": 1, "end_frame": 9,
                     "first_timestamp_sec": 0.1, "last_timestamp_sec": 0.9, "n_detections": 9}

    def test_missing_file_warns(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            tracks = ec.load_tracks_data(tmp_path, self._recs())
        assert "APPROXIMATE" in caplog.text and len(tracks) == 2


class TestCropsData:
    def test_build(self) -> None:
        recs = [{"track_id": 1, "frame_idx": 2, "timestamp_sec": 0.2, "bbox_xyxy": [1, 2, 3, 4],
                 "conf": 0.5, "crop_path": "v/1/f000002.jpg"}]
        (c,) = ec.build_crops_data(recs, np.ones((1, 3), dtype=np.float32))
        assert c["blur_score"] is None and c["embedding"] == [1.0, 1.0, 1.0] and c["track_id"] == 1

    def test_old_format_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "data/crops/v/1").mkdir(parents=True)
        (tmp_path / "data/crops/v/1/f.jpg").write_bytes(b"x")
        with pytest.raises(ValueError, match="Re-run the tracker"):
            ec.check_crop_path_format([{"crop_path": "data/crops/v/1/f.jpg"}], Path("other_root"), "v")


class TestVideoPaths:
    def test_roundtrip_inside_root(self) -> None:
        root = get_video_root()
        stored = video_path_for_storage(root / "x.mp4")
        assert stored == "x.mp4"
        assert resolve_video_path(stored) == root / "x.mp4"

    def test_outside_root_is_absolute(self, tmp_path: Path) -> None:
        stored = video_path_for_storage(tmp_path / "y.mp4")
        assert Path(stored).is_absolute()
        assert resolve_video_path(stored) == Path(stored)
