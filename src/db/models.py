# Table definitions (SQLAlchemy 2.0).
#
# Naming convention: a ``*_pk`` column is a foreign key to the primary key of another
# table; ``video_id`` (string) and ``tracker_id`` are external IDs that come from the
# files written by the tracker.
#
# Video: one row per source video.
# Track: one tracked object per video (unique on (video_pk, tracker_id)).
# Crop:  one saved crop per track and frame (unique on (track_pk, frame_idx)) with its
#        CLIP embedding and the name of the model that produced it.
from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.database import Base
from src.utils.config import EMBEDDING_DIM


class Video(Base):
    __tablename__ = "videos"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_frames: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    tracks: Mapped[list["Track"]] = relationship(
        back_populates="video", cascade="all, delete-orphan", passive_deletes=True
    )
    crops: Mapped[list["Crop"]] = relationship(
        back_populates="video", cascade="all, delete-orphan", passive_deletes=True
    )


class Track(Base):
    __tablename__ = "tracks"
    __table_args__ = (UniqueConstraint("video_pk", "tracker_id", name="uq_tracks_video_tracker"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_pk: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"), nullable=False, index=True
    )
    tracker_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    class_name: Mapped[str] = mapped_column(String(128), nullable=False)
    start_frame: Mapped[int | None] = mapped_column(Integer, nullable=True)
    end_frame: Mapped[int | None] = mapped_column(Integer, nullable=True)
    first_timestamp_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_timestamp_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    n_detections: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    video: Mapped["Video"] = relationship(back_populates="tracks")
    crops: Mapped[list["Crop"]] = relationship(
        back_populates="track", cascade="all, delete-orphan", passive_deletes=True
    )


class Crop(Base):
    __tablename__ = "crops"
    __table_args__ = (
        UniqueConstraint("track_pk", "frame_idx", name="uq_crops_track_frame"),
        Index(
            "ix_crops_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_pk: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"), nullable=False, index=True
    )
    track_pk: Mapped[int] = mapped_column(
        ForeignKey("tracks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    frame_idx: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_xyxy: Mapped[list[float]] = mapped_column(JSON, nullable=False)
    conf: Mapped[float] = mapped_column(Float, nullable=False)
    blur_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    crop_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(128), nullable=False)

    video: Mapped["Video"] = relationship(back_populates="crops")
    track: Mapped["Track"] = relationship(back_populates="crops")
