"""DDL checks for the ORM models. They compile against the PostgreSQL dialect only (no DB)."""

from __future__ import annotations

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex, CreateTable

from src.db.models import Crop, Track, Video
from src.utils.config import EMBEDDING_DIM


def _ddl(table) -> str:
    return str(CreateTable(table).compile(dialect=postgresql.dialect()))


def _index_ddl(table, name: str) -> str:
    index = next(i for i in table.indexes if i.name == name)
    return str(CreateIndex(index).compile(dialect=postgresql.dialect()))


class TestVideosDdl:
    def test_columns(self) -> None:
        names = {c.name for c in Video.__table__.columns}
        assert names == {
            "id", "video_id", "name", "file_path", "duration_sec", "fps",
            "width", "height", "n_frames", "created_at",
        }

    def test_video_id_unique(self) -> None:
        assert Video.__table__.c.video_id.unique is True


class TestTracksDdl:
    def test_columns(self) -> None:
        names = {c.name for c in Track.__table__.columns}
        assert names == {
            "id", "video_pk", "tracker_id", "class_name", "start_frame", "end_frame",
            "first_timestamp_sec", "last_timestamp_sec", "n_detections", "created_at",
        }

    def test_fk_cascade_and_unique(self) -> None:
        ddl = _ddl(Track.__table__)
        assert "FOREIGN KEY(video_pk) REFERENCES videos (id) ON DELETE CASCADE" in ddl
        assert "CONSTRAINT uq_tracks_video_tracker UNIQUE (video_pk, tracker_id)" in ddl


class TestCropsDdl:
    def test_columns(self) -> None:
        names = {c.name for c in Crop.__table__.columns}
        assert names == {
            "id", "video_pk", "track_pk", "frame_idx", "timestamp_sec", "bbox_xyxy", "conf",
            "blur_score", "crop_path", "embedding", "embedding_model",
        }

    def test_nullability(self) -> None:
        cols = Crop.__table__.c
        assert cols.blur_score.nullable is True
        assert cols.embedding_model.nullable is False
        assert cols.conf.nullable is False

    def test_fks_cascade_and_unique(self) -> None:
        ddl = _ddl(Crop.__table__)
        assert "FOREIGN KEY(video_pk) REFERENCES videos (id) ON DELETE CASCADE" in ddl
        assert "FOREIGN KEY(track_pk) REFERENCES tracks (id) ON DELETE CASCADE" in ddl
        assert "CONSTRAINT uq_crops_track_frame UNIQUE (track_pk, frame_idx)" in ddl
        assert "embedding_model VARCHAR(128) NOT NULL" in ddl

    def test_vector_dimension_comes_from_config(self) -> None:
        assert f"embedding VECTOR({EMBEDDING_DIM}) NOT NULL" in _ddl(Crop.__table__)

    def test_hnsw_cosine_index(self) -> None:
        ddl = _index_ddl(Crop.__table__, "ix_crops_embedding_hnsw")
        assert "USING hnsw" in ddl
        assert "vector_cosine_ops" in ddl
        assert "m = 16" in ddl and "ef_construction = 64" in ddl


@pytest.mark.parametrize("model", [Video, Track])
def test_relationships_use_passive_deletes(model) -> None:
    for rel in model.__mapper__.relationships:
        if rel.direction.name == "ONETOMANY":
            assert rel.passive_deletes is True
