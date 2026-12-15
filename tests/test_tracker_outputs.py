"""Tests for the tracks.jsonl and manifest.json outputs of the tracker (no YOLO, no GPU)."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from src.vision import tracker as tracker_module
from src.vision.tracker import (
    VideoTracker,
    _TRACKER_DEFAULTS,
    build_track_records,
    get_git_commit,
    update_track_span,
)

FPS = 10.0
N_FRAMES = 10
BIG = [100.0, 100.0, 200.0, 200.0]
TINY = [100.0, 100.0, 110.0, 110.0]  # below min_box_w/h -> rejected_too_small


def _boxes(detections: list[tuple[int, list[float], int]]) -> SimpleNamespace:
    """Fake ultralytics ``boxes`` from (track_id, xyxy, class_id) tuples."""
    if not detections:
        return SimpleNamespace(
            xyxy=torch.zeros((0, 4)),
            id=None,
            conf=torch.zeros(0),
            cls=torch.zeros(0),
        )
    return SimpleNamespace(
        xyxy=torch.tensor([d[1] for d in detections], dtype=torch.float32),
        id=torch.tensor([d[0] for d in detections], dtype=torch.float32),
        conf=torch.full((len(detections),), 0.9),
        cls=torch.tensor([d[2] for d in detections], dtype=torch.float32),
    )


def _scripted_detections() -> list[list[tuple[int, list[float], int]]]:
    """Per-frame detections for 10 frames.

    * track 1 (person): present in all frames, but TINY in frames 0-1, so its first
      crop attempts are rejected and the first saved crop is at frame 2.
    * track 2: present in frames 3-9; person in 3-4, car in 5-9 -> majority "car".
    * track 3: present in frames 4-5 only, always TINY -> never saved.
    """
    frames: list[list[tuple[int, list[float], int]]] = []
    for f in range(N_FRAMES):
        dets: list[tuple[int, list[float], int]] = [(1, TINY if f < 2 else BIG, 0)]
        if f >= 3:
            dets.append((2, BIG, 0 if f < 5 else 2))
        if f in (4, 5):
            dets.append((3, TINY, 0))
        frames.append(dets)
    return frames


@pytest.fixture()
def cfg(tmp_path: Path) -> dict:
    cfg = dict(_TRACKER_DEFAULTS)
    cfg.update(
        sample_interval_sec=0.5,  # every 5 frames at 10 fps
        conf_min=0.1,
        min_box_w=30,
        min_box_h=30,
        edge_margin_px=0,
        blur_var_min=0.0,
        pad_ratio=0.0,
        output_dir=str(tmp_path / "crops"),
    )
    return cfg


def _run(cfg: dict, video_path: str = "fake.mp4", video_id: str = "vid") -> Path:
    scripted = _scripted_detections()
    frame = np.full((480, 640, 3), 180, dtype=np.uint8)
    counter = {"n": 0}

    def fake_read():
        if counter["n"] < N_FRAMES:
            counter["n"] += 1
            return True, frame.copy()
        return False, None

    cap = MagicMock()
    cap.isOpened.return_value = True
    # 3 = width, 4 = height, 5 = fps; CAP_PROP_FRAME_COUNT (7) deliberately unknown -> 0
    cap.get.side_effect = lambda prop: {3: 640.0, 4: 480.0, 5: FPS}.get(prop, 0.0)
    cap.read = fake_read

    model = MagicMock()
    model.names = {0: "person", 2: "car"}
    model.track.side_effect = [[SimpleNamespace(boxes=_boxes(d))] for d in scripted]

    with (
        patch("src.vision.tracker.YOLO", return_value=model),
        patch("src.vision.tracker.cv2.VideoCapture", return_value=cap),
    ):
        VideoTracker(cfg).process_video(video_path, video_id)
    return Path(cfg["output_dir"]) / video_id


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class TestTracksJsonl:
    def test_spans_come_from_all_detections_not_only_crops(self, cfg: dict) -> None:
        out = _run(cfg)
        tracks = {t["track_id"]: t for t in _read_jsonl(out / "tracks.jsonl")}

        # Track 1: crops filtered at frames 0-1, but the span starts at frame 0.
        assert tracks[1]["first_frame"] == 0
        assert tracks[1]["last_frame"] == 9
        assert tracks[1]["n_detections"] == 10
        meta = _read_jsonl(out / "metadata.jsonl")
        assert min(r["frame_idx"] for r in meta if r["track_id"] == 1) == 2

    def test_n_crops_matches_metadata(self, cfg: dict) -> None:
        out = _run(cfg)
        tracks = {t["track_id"]: t for t in _read_jsonl(out / "tracks.jsonl")}
        meta = _read_jsonl(out / "metadata.jsonl")
        for track_id, track in tracks.items():
            assert track["n_crops"] == sum(1 for r in meta if r["track_id"] == track_id)
        assert tracks[1]["n_crops"] == 2  # frames 2 and 7
        assert tracks[2]["n_crops"] == 2  # frames 3 and 8

    def test_track_without_saved_crops_is_still_listed(self, cfg: dict) -> None:
        out = _run(cfg)
        tracks = {t["track_id"]: t for t in _read_jsonl(out / "tracks.jsonl")}
        assert tracks[3]["n_crops"] == 0
        assert tracks[3]["n_detections"] == 2
        assert (tracks[3]["first_frame"], tracks[3]["last_frame"]) == (4, 5)

    def test_class_is_majority_class(self, cfg: dict) -> None:
        out = _run(cfg)
        tracks = {t["track_id"]: t for t in _read_jsonl(out / "tracks.jsonl")}
        assert (tracks[1]["class_id"], tracks[1]["class_name"]) == (0, "person")
        assert (tracks[2]["class_id"], tracks[2]["class_name"]) == (2, "car")  # 5 car vs 2 person

    def test_fields_and_timestamps(self, cfg: dict) -> None:
        out = _run(cfg)
        tracks = _read_jsonl(out / "tracks.jsonl")
        assert [t["track_id"] for t in tracks] == [1, 2, 3]
        expected_keys = {
            "video_id", "track_id", "class_id", "class_name", "first_frame", "last_frame",
            "first_timestamp_sec", "last_timestamp_sec", "n_detections", "n_crops",
        }
        assert all(set(t) == expected_keys for t in tracks)
        t1 = tracks[0]
        assert t1["video_id"] == "vid"
        assert t1["first_timestamp_sec"] == 0.0
        assert t1["last_timestamp_sec"] == pytest.approx(0.9)

    def test_tie_between_classes_goes_to_first_seen(self) -> None:
        spans: dict = {}
        update_track_span(spans, 7, 2, 0)  # car first
        update_track_span(spans, 7, 0, 1)
        update_track_span(spans, 7, 2, 2)
        update_track_span(spans, 7, 0, 3)
        rec = build_track_records(spans, {}, "v", 10.0, {0: "person", 2: "car"})[0]
        assert rec["class_name"] == "car"
        assert rec["n_detections"] == 4
        assert rec["n_crops"] == 0


class TestManifest:
    def test_manifest_content(self, cfg: dict) -> None:
        out = _run(cfg, video_path="some/dir/fake.mp4", video_id="vid")
        manifest = json.loads((out / "manifest.json").read_text())

        assert manifest["video_id"] == "vid"
        assert manifest["video_path"] == "some/dir/fake.mp4"  # as passed in
        assert manifest["fps"] == FPS
        assert (manifest["frame_w"], manifest["frame_h"]) == (640, 480)
        # Frames actually read, not CAP_PROP_FRAME_COUNT (which the mock reports as 0).
        assert manifest["n_frames"] == N_FRAMES
        assert manifest["duration_sec"] == pytest.approx(N_FRAMES / FPS)
        assert manifest["weights"] == cfg["weights"]
        assert manifest["config"] == json.loads(json.dumps(cfg))
        assert manifest["git_commit"] is None or isinstance(manifest["git_commit"], str)
        created = datetime.fromisoformat(manifest["created_at"])
        assert created.tzinfo is not None

    def test_manifest_config_is_a_copy(self, cfg: dict) -> None:
        out = _run(cfg)
        manifest = json.loads((out / "manifest.json").read_text())
        manifest["config"]["classes"].append(99)
        assert 99 not in cfg["classes"]


class TestGitCommit:
    def test_returns_none_outside_a_repository(self, tmp_path: Path) -> None:
        assert get_git_commit(tmp_path) is None

    def test_returns_none_when_git_is_missing(self) -> None:
        with patch.object(tracker_module.subprocess, "run", side_effect=FileNotFoundError):
            assert get_git_commit() is None

    def test_returns_none_on_timeout(self) -> None:
        err = subprocess.TimeoutExpired(cmd="git", timeout=5)
        with patch.object(tracker_module.subprocess, "run", side_effect=err):
            assert get_git_commit() is None


class TestEmptyCropStat:
    def test_zero_area_box_counts_as_rejected_empty_crop(self, cfg: dict) -> None:
        cfg.update(min_box_w=0, min_box_h=0)
        frame = np.full((480, 640, 3), 180, dtype=np.uint8)
        counter = {"n": 0}

        def fake_read():
            if counter["n"] < 1:
                counter["n"] += 1
                return True, frame.copy()
            return False, None

        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.get.side_effect = lambda prop: {3: 640.0, 4: 480.0, 5: FPS}.get(prop, 0.0)
        cap.read = fake_read
        model = MagicMock()
        model.names = {0: "person"}
        zero_area = [100.0, 100.0, 100.0, 100.0]
        model.track.return_value = [SimpleNamespace(boxes=_boxes([(1, zero_area, 0)]))]

        with (
            patch("src.vision.tracker.YOLO", return_value=model),
            patch("src.vision.tracker.cv2.VideoCapture", return_value=cap),
        ):
            VideoTracker(cfg).process_video("fake.mp4", "vid")

        stats = json.loads((Path(cfg["output_dir"]) / "vid" / "stats.json").read_text())
        assert stats["rejected_empty_crop"] == 1
        assert stats["accepted"] == 0
        assert stats["attempts"] == stats["accepted"] + sum(
            v for k, v in stats.items() if k.startswith("rejected_")
        )
