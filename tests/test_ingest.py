"""DB-free tests for src.db.ingest (validation, row builders, compiled statements)."""

from __future__ import annotations

import pytest
from sqlalchemy.dialects import postgresql

from src.db.ingest import (
    build_crop_rows,
    build_track_rows,
    build_video_upsert,
    build_video_values,
    chunked,
    validate_ingest_data,
)
from src.db.models import Crop, Track
from src.utils.config import EMBEDDING_DIM


def _emb(value: float = 0.1) -> list[float]:
    return [value] * EMBEDDING_DIM


def _track(tracker_id: int = 1) -> dict:
    return {
        "tracker_id": tracker_id, "class_name": "person", "start_frame": 0, "end_frame": 10,
        "first_timestamp_sec": 0.0, "last_timestamp_sec": 0.4, "n_detections": 5,
    }


def _crop(track_id: int = 1, frame_idx: int = 0, embedding: list[float] | None = None) -> dict:
    return {
        "track_id": track_id, "frame_idx": frame_idx, "timestamp_sec": frame_idx / 25,
        "bbox_xyxy": [1, 2, 3, 4], "conf": 0.9, "blur_score": None,
        "crop_path": f"v/{track_id}/f{frame_idx:06d}.jpg",
        "embedding": embedding if embedding is not None else _emb(),
    }


class TestChunked:
    def test_splits_into_batches(self) -> None:
        assert [list(c) for c in chunked(list(range(5)), 2)] == [[0, 1], [2, 3], [4]]

    def test_empty(self) -> None:
        assert list(chunked([], 3)) == []

    def test_invalid_size(self) -> None:
        with pytest.raises(ValueError):
            list(chunked([1], 0))


class TestValidate:
    def test_valid(self) -> None:
        validate_ingest_data([_track()], [_crop(frame_idx=0), _crop(frame_idx=1)], "m")

    def test_empty_model(self) -> None:
        with pytest.raises(ValueError, match="embedding_model"):
            validate_ingest_data([_track()], [], "")

    def test_wrong_dim_reports_index(self) -> None:
        with pytest.raises(ValueError, match=r"crops_data\[1\].*length"):
            validate_ingest_data([_track()], [_crop(), _crop(frame_idx=1, embedding=[0.0])], "m")

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_non_finite(self, bad: float) -> None:
        emb = _emb()
        emb[3] = bad
        with pytest.raises(ValueError, match=r"crops_data\[0\].*NaN"):
            validate_ingest_data([_track()], [_crop(embedding=emb)], "m")

    def test_duplicate_track_frame(self) -> None:
        with pytest.raises(ValueError, match="duplicate"):
            validate_ingest_data([_track()], [_crop(), _crop()], "m")

    def test_unknown_track(self) -> None:
        with pytest.raises(ValueError, match="not in tracks_data"):
            validate_ingest_data([_track(1)], [_crop(track_id=2)], "m")

    def test_duplicate_tracker_id(self) -> None:
        with pytest.raises(ValueError, match="duplicate tracker_id"):
            validate_ingest_data([_track(1), _track(1)], [], "m")


class TestBuilders:
    def test_video_values_requires_fields(self) -> None:
        with pytest.raises(ValueError, match="file_path"):
            build_video_values({"video_id": "v", "name": "v.mp4"})

    def test_video_values_drops_unknown_keys(self) -> None:
        values = build_video_values({"video_id": "v", "name": "v.mp4", "file_path": "v.mp4", "extra": 1})
        assert "extra" not in values and values["fps"] is None

    def test_rows_only_contain_model_columns(self) -> None:
        track_rows = build_track_rows(7, [_track()])
        crop_rows = build_crop_rows(7, {1: 42}, [_crop()], "clip")
        assert set(track_rows[0]) <= set(Track.__table__.columns.keys())
        assert set(crop_rows[0]) <= set(Crop.__table__.columns.keys())
        assert crop_rows[0]["track_pk"] == 42
        assert crop_rows[0]["video_pk"] == 7
        assert crop_rows[0]["embedding_model"] == "clip"
        assert crop_rows[0]["conf"] == 0.9

    def test_statements_compile_for_postgres(self) -> None:
        dialect = postgresql.dialect()
        upsert = str(
            build_video_upsert(
                build_video_values({"video_id": "v", "name": "v.mp4", "file_path": "v.mp4"})
            ).compile(dialect=dialect)
        )
        assert "ON CONFLICT (video_id) DO UPDATE" in upsert and "RETURNING videos.id" in upsert

        from sqlalchemy.dialects.postgresql import insert

        crop_sql = str(
            insert(Crop).values(**build_crop_rows(1, {1: 2}, [_crop()], "clip")[0]).compile(dialect=dialect)
        )
        assert "embedding_model" in crop_sql and "track_pk" in crop_sql
        track_sql = str(insert(Track).values(**build_track_rows(1, [_track()])[0]).compile(dialect=dialect))
        assert "video_pk" in track_sql
