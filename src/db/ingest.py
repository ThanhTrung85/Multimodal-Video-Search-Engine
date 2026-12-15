"""Ingest one video (tracks + crop embeddings) into PostgreSQL.

Semantics are "replace": re-ingesting a video leaves the row counts unchanged. The
``videos`` row is upserted, the old tracks of that video are deleted (their crops
disappear through ``ON DELETE CASCADE``), then the new tracks and crops are inserted,
all inside ONE transaction.

The input is validated by pure functions *before* anything is written.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Iterator, Sequence

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import Insert, insert

from src.db.database import init_db, session_scope
from src.db.models import Crop, Track, Video
from src.utils.config import EMBEDDING_DIM

logger = logging.getLogger(__name__)

CROP_BATCH_SIZE = 1000

_VIDEO_REQUIRED = ("video_id", "name", "file_path")
_VIDEO_COLUMNS = ("video_id", "name", "file_path", "fps", "duration_sec", "width", "height", "n_frames")
_VIDEO_UPDATE_COLUMNS = ("name", "file_path", "fps", "duration_sec", "width", "height", "n_frames")
_TRACK_COLUMNS = (
    "tracker_id", "class_name", "start_frame", "end_frame",
    "first_timestamp_sec", "last_timestamp_sec", "n_detections",
)


def chunked(rows: Sequence[Any], size: int = CROP_BATCH_SIZE) -> Iterator[Sequence[Any]]:
    """Yield consecutive slices of *rows* with at most *size* items each."""
    if size < 1:
        raise ValueError(f"size must be >= 1, got {size}")
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def validate_ingest_data(
    tracks_data: Sequence[dict],
    crops_data: Sequence[dict],
    embedding_model: str,
    embedding_dim: int = EMBEDDING_DIM,
) -> None:
    """Check the input before any write; raise ``ValueError`` on the first bad row.

    * ``embedding_model`` is a non-empty string;
    * ``tracks_data`` has no duplicate ``tracker_id``;
    * every crop embedding has ``embedding_dim`` finite numbers;
    * no two crops share ``(track_id, frame_idx)``;
    * every crop ``track_id`` exists in ``tracks_data``.
    """
    if not embedding_model:
        raise ValueError("embedding_model must be a non-empty string")

    tracker_ids: set[int] = set()
    for i, track in enumerate(tracks_data):
        tracker_id = track["tracker_id"]
        if tracker_id in tracker_ids:
            raise ValueError(f"tracks_data[{i}]: duplicate tracker_id {tracker_id}")
        tracker_ids.add(tracker_id)

    seen: set[tuple[int, int]] = set()
    for i, crop in enumerate(crops_data):
        embedding = crop["embedding"]
        if len(embedding) != embedding_dim:
            raise ValueError(
                f"crops_data[{i}]: embedding has length {len(embedding)}, expected {embedding_dim}"
            )
        if not all(math.isfinite(float(x)) for x in embedding):
            raise ValueError(f"crops_data[{i}]: embedding contains NaN or infinite values")
        if crop["track_id"] not in tracker_ids:
            raise ValueError(f"crops_data[{i}]: track_id {crop['track_id']} is not in tracks_data")
        key = (crop["track_id"], crop["frame_idx"])
        if key in seen:
            raise ValueError(f"crops_data[{i}]: duplicate (track_id, frame_idx) = {key}")
        seen.add(key)


def build_video_values(video_info: dict) -> dict[str, Any]:
    """Keep only ``videos`` columns from *video_info*; ``video_id``, ``name`` and ``file_path`` are required."""
    missing = [k for k in _VIDEO_REQUIRED if not video_info.get(k)]
    if missing:
        raise ValueError(f"video_info is missing required field(s): {', '.join(missing)}")
    return {k: video_info.get(k) for k in _VIDEO_COLUMNS}


def build_video_upsert(values: dict[str, Any]) -> Insert:
    """INSERT ... ON CONFLICT (video_id) DO UPDATE ... RETURNING id."""
    stmt = insert(Video).values(**values)
    stmt = stmt.on_conflict_do_update(
        index_elements=["video_id"],
        set_={col: stmt.excluded[col] for col in _VIDEO_UPDATE_COLUMNS},
    )
    return stmt.returning(Video.id)


def build_track_rows(video_pk: int, tracks_data: Sequence[dict]) -> list[dict[str, Any]]:
    """Rows for ``insert(Track)``; only keys that exist as columns."""
    return [{"video_pk": video_pk, **{k: t.get(k) for k in _TRACK_COLUMNS}} for t in tracks_data]


def build_crop_rows(
    video_pk: int,
    track_pk_by_tracker_id: dict[int, int],
    crops_data: Sequence[dict],
    embedding_model: str,
) -> list[dict[str, Any]]:
    """Rows for ``insert(Crop)``; only keys that exist as columns."""
    rows: list[dict[str, Any]] = []
    for crop in crops_data:
        rows.append(
            {
                "video_pk": video_pk,
                "track_pk": track_pk_by_tracker_id[crop["track_id"]],
                "frame_idx": crop["frame_idx"],
                "timestamp_sec": crop["timestamp_sec"],
                "bbox_xyxy": [float(v) for v in crop["bbox_xyxy"]],
                "conf": crop["conf"],
                "blur_score": crop.get("blur_score"),
                "crop_path": crop["crop_path"],
                "embedding": [float(v) for v in crop["embedding"]],
                "embedding_model": embedding_model,
            }
        )
    return rows


def ingest_video_data(
    video_info: dict,
    tracks_data: list[dict],
    crops_data: list[dict],
    embedding_model: str,
) -> None:
    """Replace one video (row, tracks, crops) in the database in a single transaction.

    Args:
        video_info: ``video_id``, ``name``, ``file_path`` and optionally ``fps``,
            ``duration_sec``, ``width``, ``height``, ``n_frames``.
        tracks_data: one dict per track with ``tracker_id``, ``class_name``,
            ``start_frame``, ``end_frame``, ``first_timestamp_sec``,
            ``last_timestamp_sec``, ``n_detections``.
        crops_data: one dict per crop with ``track_id`` (the tracker id),
            ``frame_idx``, ``timestamp_sec``, ``bbox_xyxy``, ``conf``, ``blur_score``
            (optional), ``crop_path`` and ``embedding``.
        embedding_model: name of the model that produced the embeddings.

    Raises:
        ValueError: the input is invalid (nothing is written).
    """
    video_values = build_video_values(video_info)
    validate_ingest_data(tracks_data, crops_data, embedding_model)

    init_db()  # tables and the pgvector extension must exist

    with session_scope() as session:
        video_pk = session.execute(build_video_upsert(video_values)).scalar_one()

        # Crops are removed by ON DELETE CASCADE.
        session.execute(delete(Track).where(Track.video_pk == video_pk))
        if tracks_data:
            session.execute(insert(Track), build_track_rows(video_pk, tracks_data))

        track_pk_by_tracker_id = {
            tracker_id: pk
            for pk, tracker_id in session.execute(
                select(Track.id, Track.tracker_id).where(Track.video_pk == video_pk)
            )
        }

        crop_rows = build_crop_rows(video_pk, track_pk_by_tracker_id, crops_data, embedding_model)
        for batch in chunked(crop_rows, CROP_BATCH_SIZE):
            session.execute(insert(Crop), list(batch))

    # Reached only after session_scope() has committed.
    logger.info(
        "Ingested video '%s': %d tracks, %d crops (model %s).",
        video_values["video_id"], len(tracks_data), len(crop_rows), embedding_model,
    )
