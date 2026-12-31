"""Fast API tests: no database, no real CLIP model (DB lookups and search are patched)."""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

import src.api.main as api_main
import src.utils.config as config_module
from src.api.main import RangeNotSatisfiableError, parse_range
from src.utils.config import EMBEDDING_DIM


class TestParseRange:
    SIZE = 1000

    def test_closed_range(self):
        assert parse_range("bytes=0-99", self.SIZE) == (0, 99)

    def test_open_ended_range(self):
        assert parse_range("bytes=100-", self.SIZE) == (100, 999)

    def test_suffix_range(self):
        assert parse_range("bytes=-100", self.SIZE) == (900, 999)

    def test_suffix_larger_than_file(self):
        assert parse_range("bytes=-5000", self.SIZE) == (0, 999)

    def test_end_clamped_to_size(self):
        assert parse_range("bytes=500-999999", self.SIZE) == (500, 999)

    @pytest.mark.parametrize("header", ["bytes=1000-", "bytes=999999999999-", "bytes=1000-1200"])
    def test_start_beyond_size(self, header):
        with pytest.raises(RangeNotSatisfiableError):
            parse_range(header, self.SIZE)

    @pytest.mark.parametrize(
        "header",
        ["bytes=abc", "bytes=-", "bytes=a-b", "items=0-99", "0-99", "bytes=5-2", "bytes=-0", "bytes=1-2-3"],
    )
    def test_malformed(self, header):
        with pytest.raises(RangeNotSatisfiableError):
            parse_range(header, self.SIZE)

    def test_multiple_ranges_ignored(self):
        assert parse_range("bytes=0-10,20-30", self.SIZE) is None


class FakeEmbedder:
    model_name = "fake/model"

    def embed_text(self, text):
        return np.ones(EMBEDDING_DIM, dtype=np.float32) / np.sqrt(EMBEDDING_DIM)


def _result_row(crop_id: int = 7) -> dict:
    return {
        "crop_id": crop_id, "video_id": "vid", "track_pk": 1, "tracker_id": 3,
        "class_name": "person", "frame_idx": 10, "timestamp_sec": 0.4,
        "bbox_xyxy": [1.0, 2.0, 3.0, 4.0], "frame_w": 640, "frame_h": 480,
        "track_start_sec": 0.0, "track_end_sec": 1.0,
        "cosine_distance": 0.2, "similarity_score": 0.8,
    }


@pytest.fixture
def client(monkeypatch):
    # No `with` block: the lifespan (DB init + CLIP loading) is not run.
    monkeypatch.setitem(api_main.ai_models, "embedder", FakeEmbedder())
    return TestClient(api_main.app, raise_server_exceptions=False)


class TestSearchEndpoint:
    def test_returns_results_with_thumbnail_url(self, client, monkeypatch):
        captured = {}

        def fake_search(**kwargs):
            captured.update(kwargs)
            return [_result_row(7)]

        monkeypatch.setattr(api_main, "search_similar_crops", fake_search)
        resp = client.post(
            "/api/search",
            json={"query": "a person walking", "top_k": 3, "video_ids": ["vid"], "class_names": ["person"]},
        )
        assert resp.status_code == 200
        item = resp.json()["results"][0]
        assert item["thumbnail_url"] == "/api/crops/7/thumbnail"
        assert item["track_start_sec"] == 0.0 and item["frame_w"] == 640
        assert "crop_path" not in item and "video_path" not in item
        assert captured["model_name"] == "fake/model"
        assert captured["top_k"] == 3
        assert captured["video_ids"] == ["vid"] and captured["class_names"] == ["person"]

    @pytest.mark.parametrize("query", ["", "   \t", "x" * 301])
    def test_invalid_query_rejected(self, client, query):
        assert client.post("/api/search", json={"query": query}).status_code == 422

    def test_embedder_not_ready_returns_503(self, client, monkeypatch):
        monkeypatch.delitem(api_main.ai_models, "embedder")
        assert client.post("/api/search", json={"query": "a car"}).status_code == 503

    def test_internal_error_does_not_leak_details(self, client, monkeypatch):
        def boom(**kwargs):
            raise RuntimeError("secret connection string")

        monkeypatch.setattr(api_main, "search_similar_crops", boom)
        resp = client.post("/api/search", json={"query": "a car"})
        assert resp.status_code == 500
        assert "secret" not in resp.text


@pytest.fixture
def video_root(tmp_path, monkeypatch):
    root = tmp_path / "videos"
    root.mkdir()
    (root / "clip.mp4").write_bytes(bytes(range(256)) * 8)  # 2048 bytes
    (tmp_path / "outside.mp4").write_bytes(b"x" * 100)
    monkeypatch.setattr(api_main, "get_video_root", lambda *a, **k: root)
    monkeypatch.setattr(config_module, "get_video_root", lambda *a, **k: root)
    return root


def _patch_video(monkeypatch, file_path):
    monkeypatch.setattr(api_main, "_lookup_video_file_path", lambda video_id: file_path)


class TestStreamEndpoint:
    def test_range_returns_206(self, client, video_root, monkeypatch):
        _patch_video(monkeypatch, "clip.mp4")
        resp = client.get("/api/videos/v/stream", headers={"Range": "bytes=0-99"})
        assert resp.status_code == 206
        assert resp.headers["content-range"] == "bytes 0-99/2048"
        assert resp.headers["content-length"] == "100"
        assert resp.headers["accept-ranges"] == "bytes"
        assert resp.headers["content-type"] == "video/mp4"
        assert resp.content == (video_root / "clip.mp4").read_bytes()[:100]

    def test_suffix_range(self, client, video_root, monkeypatch):
        _patch_video(monkeypatch, "clip.mp4")
        resp = client.get("/api/videos/v/stream", headers={"Range": "bytes=-100"})
        assert resp.status_code == 206
        assert resp.headers["content-range"] == "bytes 1948-2047/2048"
        assert len(resp.content) == 100

    @pytest.mark.parametrize("header", ["bytes=999999999999-", "bytes=abc"])
    def test_unsatisfiable_returns_416(self, client, video_root, monkeypatch, header):
        _patch_video(monkeypatch, "clip.mp4")
        resp = client.get("/api/videos/v/stream", headers={"Range": header})
        assert resp.status_code == 416
        assert resp.headers["content-range"] == "bytes */2048"

    def test_no_range_streams_full_file(self, client, video_root, monkeypatch):
        _patch_video(monkeypatch, "clip.mp4")
        resp = client.get("/api/videos/v/stream")
        assert resp.status_code == 200
        assert resp.headers["content-length"] == "2048"
        assert resp.headers["accept-ranges"] == "bytes"
        assert resp.content == (video_root / "clip.mp4").read_bytes()

    def test_multi_range_returns_full_file(self, client, video_root, monkeypatch):
        _patch_video(monkeypatch, "clip.mp4")
        resp = client.get("/api/videos/v/stream", headers={"Range": "bytes=0-1,5-6"})
        assert resp.status_code == 200
        assert len(resp.content) == 2048

    def test_unknown_video_404(self, client, video_root, monkeypatch):
        _patch_video(monkeypatch, None)
        assert client.get("/api/videos/v/stream").status_code == 404

    @pytest.mark.parametrize("stored", ["../outside.mp4", "OUTSIDE_ABS", "missing.mp4"])
    def test_path_outside_root_or_missing_404(self, client, video_root, monkeypatch, stored):
        if stored == "OUTSIDE_ABS":
            stored = str(video_root.parent / "outside.mp4")
        _patch_video(monkeypatch, stored)
        assert client.get("/api/videos/v/stream").status_code == 404


@pytest.fixture
def crops_root(tmp_path, monkeypatch):
    root = tmp_path / "crops"
    (root / "vid" / "3").mkdir(parents=True)
    (root / "vid" / "3" / "f000010.jpg").write_bytes(b"\xff\xd8\xff\xe0fakejpeg")
    (tmp_path / "secret.jpg").write_bytes(b"secret")
    monkeypatch.setattr(api_main, "_crops_root", lambda: root)
    return root


class TestThumbnailEndpoint:
    def test_returns_jpeg(self, client, crops_root, monkeypatch):
        monkeypatch.setattr(api_main, "_lookup_crop_path", lambda crop_id: "vid/3/f000010.jpg")
        resp = client.get("/api/crops/7/thumbnail")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/jpeg"
        assert resp.headers["cache-control"] == "public, max-age=3600"
        assert resp.content.startswith(b"\xff\xd8")

    @pytest.mark.parametrize("stored", ["../secret.jpg", "vid/../../secret.jpg", "ABS", None, "vid/3/nope.jpg"])
    def test_traversal_or_missing_404(self, client, crops_root, monkeypatch, stored):
        if stored == "ABS":
            stored = str(crops_root.parent / "secret.jpg")
        monkeypatch.setattr(api_main, "_lookup_crop_path", lambda crop_id: stored)
        resp = client.get("/api/crops/7/thumbnail")
        assert resp.status_code == 404
        assert b"secret" not in resp.content


class TestHealthEndpoint:
    def test_ok(self, client, monkeypatch):
        monkeypatch.setattr(api_main, "_models_in_db", lambda: {"fake/model": 12})
        body = client.get("/api/health").json()
        assert body == {
            "status": "ok", "embedding_model": "fake/model",
            "db_ok": True, "models_in_db": {"fake/model": 12},
        }

    def test_db_down_is_degraded(self, client, monkeypatch):
        def fail():
            raise RuntimeError("db down")

        monkeypatch.setattr(api_main, "_models_in_db", fail)
        body = client.get("/api/health").json()
        assert body["status"] == "degraded" and body["db_ok"] is False


class TestCorsOrigins:
    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("CORS_ORIGINS", "http://a.test, http://b.test ,")
        assert api_main._cors_origins() == ["http://a.test", "http://b.test"]

    def test_from_config(self, monkeypatch):
        monkeypatch.delenv("CORS_ORIGINS", raising=False)
        assert "http://localhost:5173" in api_main._cors_origins()


class _FakeRow:
    def __init__(self, mapping: dict):
        self._mapping = mapping


class _FakeSession:
    def __init__(self, rows):
        self.rows = rows
        self.statements = []

    def execute(self, stmt):
        self.statements.append(stmt)
        rows = self.rows

        class _Result:
            def all(self_inner):
                return rows

        return _Result()


class TestVideosEndpoint:
    def test_lists_videos_without_file_path(self, client, monkeypatch):
        rows = [
            {"video_id": "a", "name": "a.mp4", "duration_sec": 18.24, "fps": 25.0,
             "width": 3240, "height": 2160, "file_path": "/secret/a.mp4"},
            {"video_id": "b", "name": "b.mp4", "duration_sec": None, "fps": None,
             "width": None, "height": None},
        ]
        monkeypatch.setattr(api_main, "_list_videos", lambda: rows)
        resp = client.get("/api/videos")
        assert resp.status_code == 200
        body = resp.json()
        assert [v["video_id"] for v in body] == ["a", "b"]
        assert body[0] == {"video_id": "a", "name": "a.mp4", "duration_sec": 18.24,
                           "fps": 25.0, "width": 3240, "height": 2160}
        assert "file_path" not in resp.text and "secret" not in resp.text

    def test_query_is_ordered_by_video_id_and_selects_no_path(self, monkeypatch):
        from contextlib import contextmanager

        session = _FakeSession([_FakeRow({"video_id": "a", "name": "a", "duration_sec": 1.0,
                                          "fps": 25.0, "width": 10, "height": 10})])

        @contextmanager
        def fake_scope():
            yield session

        monkeypatch.setattr(api_main, "session_scope", fake_scope)
        assert api_main._list_videos()[0]["video_id"] == "a"
        sql = str(session.statements[0]).lower()
        assert "order by videos.video_id" in sql
        assert "file_path" not in sql

    def test_empty_list(self, client, monkeypatch):
        monkeypatch.setattr(api_main, "_list_videos", lambda: [])
        resp = client.get("/api/videos")
        assert resp.status_code == 200 and resp.json() == []
