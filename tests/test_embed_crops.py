"""Fast tests for src.vision.embed_crops.embed_video (fake embedder, no CLIP, no DB)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest


class TestEmbedVideo:
    def test_embed_video_skips_bad_middle_crop_and_keeps_order(self, tmp_path: Path) -> None:
        class FakeEmbedder:
            model_name = "fake"
            dim = 2

            @staticmethod
            def embed_images_with_indices(paths: list[str], batch_size: int = 64):
                embeddings = []
                valid_idx = []
                for idx, path in enumerate(paths):
                    if not Path(path).exists() or "bad" in Path(path).parts:
                        continue
                    embeddings.append(np.array([idx, idx + 1], dtype=np.float32))
                    valid_idx.append(idx)
                if not embeddings:
                    return np.empty((0, 2), dtype=np.float32), []
                return np.vstack(embeddings), valid_idx

        crops_root = tmp_path / "crops"
        video_dir = crops_root / "vid_one"
        video_dir.mkdir(parents=True)
        for rel in ["vid_one/1/f000000.jpg", "vid_one/1/f000001.jpg", "vid_one/1/f000002.jpg"]:
            path = crops_root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"img")

        records = [
            {"video_id": "vid_one", "track_id": 1, "frame_idx": 0, "crop_path": "vid_one/1/f000000.jpg"},
            {"video_id": "vid_one", "track_id": 1, "frame_idx": 1, "crop_path": "vid_one/bad/f000001.jpg"},
            {"video_id": "vid_one", "track_id": 1, "frame_idx": 2, "crop_path": "vid_one/1/f000002.jpg"},
        ]
        meta_path = video_dir / "metadata.jsonl"
        with open(meta_path, "w") as f:
            for row in records:
                f.write(json.dumps(row) + "\n")

        out_dir = tmp_path / "embeddings"
        fake = FakeEmbedder()
        from src.vision.embed_crops import embed_video

        embed_video("vid_one", fake, crops_dir=str(crops_root), output_dir=str(out_dir), ingest_db=False)

        npy_path = out_dir / "vid_one.npy"
        meta_out = out_dir / "vid_one_meta.jsonl"
        assert npy_path.exists()
        assert meta_out.exists()
        assert np.load(npy_path).shape == (2, 2)
        with open(meta_out) as f:
            saved = [json.loads(line) for line in f]
        assert [r["frame_idx"] for r in saved] == [0, 2]

    def test_embed_video_all_failures_skip_output(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        class FakeEmbedder:
            model_name = "fake"
            dim = 2

            @staticmethod
            def embed_images_with_indices(paths: list[str], batch_size: int = 64):
                return np.empty((0, 2), dtype=np.float32), []

        crops_root = tmp_path / "crops"
        video_dir = crops_root / "vid_bad"
        video_dir.mkdir(parents=True)
        records = [{"video_id": "vid_bad", "track_id": 1, "frame_idx": 0, "crop_path": "vid_bad/1/f000000.jpg"}]
        with open(video_dir / "metadata.jsonl", "w") as f:
            f.write(json.dumps(records[0]) + "\n")

        out_dir = tmp_path / "embeddings"
        from src.vision.embed_crops import embed_video

        with caplog.at_level("ERROR"):
            embed_video("vid_bad", FakeEmbedder(), crops_dir=str(crops_root), output_dir=str(out_dir), ingest_db=False)

        assert not (out_dir / "vid_bad.npy").exists()
        assert not (out_dir / "vid_bad_meta.jsonl").exists()
        assert "No valid crop embeddings" in caplog.text

    def test_two_videos_do_not_share_state(self, tmp_path: Path) -> None:
        class FakeEmbedder:
            model_name = "fake"
            dim = 2
            def __init__(self, fail_on: set[int] | None = None):
                self.fail_on = fail_on or set()

            def embed_images_with_indices(self, paths: list[str], batch_size: int = 64):
                embeddings = []
                valid_idx = []
                for idx, path in enumerate(paths):
                    if idx in self.fail_on:
                        continue
                    embeddings.append(np.array([idx, idx + 1], dtype=np.float32))
                    valid_idx.append(idx)
                return np.vstack(embeddings), valid_idx

        crops_root = tmp_path / "crops"
        from src.vision.embed_crops import embed_video
        for video_id, fail_on in [("vid_a", set()), ("vid_b", {0})]:
            video_dir = crops_root / video_id
            video_dir.mkdir(parents=True)
            records = [
                {"video_id": video_id, "track_id": 1, "frame_idx": 0, "crop_path": f"{video_id}/1/f000000.jpg"},
                {"video_id": video_id, "track_id": 1, "frame_idx": 1, "crop_path": f"{video_id}/1/f000001.jpg"},
            ]
            for row in records:
                path = crops_root / row["crop_path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"img")
            with open(video_dir / "metadata.jsonl", "w") as f:
                for row in records:
                    f.write(json.dumps(row) + "\n")

        embed_video("vid_a", FakeEmbedder(), crops_dir=str(crops_root), output_dir=str(tmp_path / "embeddings_a"), ingest_db=False)
        embed_video("vid_b", FakeEmbedder(fail_on={0}), crops_dir=str(crops_root), output_dir=str(tmp_path / "embeddings_b"), ingest_db=False)

        assert np.load(tmp_path / "embeddings_a" / "vid_a.npy").shape == (2, 2)
        assert np.load(tmp_path / "embeddings_b" / "vid_b.npy").shape == (1, 2)
        assert np.load(tmp_path / "embeddings_b" / "vid_b.npy")[0].tolist() == [1, 2]
