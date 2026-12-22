# Two-stage K-NN search: a candidate CTE that can use the HNSW index, then a
# per-track dedup (DISTINCT ON) over that candidate set only, then the final join
# to return human-readable fields. Never run DISTINCT ON or an ORDER BY over the
# whole crops table.
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError

from src.db.database import session_scope
from src.db.models import Crop, Track, Video
from src.utils.config import DEFAULT_CONFIG_PATH, load_section

logger = logging.getLogger(__name__)

_SEARCH_DEFAULTS: dict[str, Any] = {
    "candidates_factor": 20,
    "max_candidates": 1000,
}

# Hard ceiling for hnsw.ef_search regardless of configured max_candidates.
_MAX_EF_SEARCH = 1000


def _load_search_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the ``search`` section of vision.yaml, falling back to built-in defaults."""
    return load_section(config_path or DEFAULT_CONFIG_PATH, "search", _SEARCH_DEFAULTS)


def compute_n_cand(top_k: int, candidates_factor: int, max_candidates: int) -> int:
    """Number of candidate crops to fetch before per-track dedup.

    At least 100 (so small top_k still gets a reasonable candidate pool), at most
    ``max_candidates``.
    """
    return min(max(top_k * candidates_factor, 100), max_candidates)


def _build_statement(
    query_vector: list[float],
    model_name: str,
    top_k: int,
    n_cand: int,
    video_ids: list[str] | None,
    class_names: list[str] | None,
):
    """Build the two-stage search statement (SQLAlchemy Core).

    ``cand`` is the only part of the statement that reads the ``crops`` table ordered
    by distance with a LIMIT, so it is the only part that can use the HNSW index.
    ``best`` applies DISTINCT ON to the (small) candidate set, never to ``crops``
    directly. The outer select joins back to ``crops``/``tracks``/``videos`` only to
    fetch display fields for the already-deduped rows in ``best``.
    """
    distance_expr = Crop.embedding.cosine_distance(query_vector)

    cand_filters = [Crop.embedding_model == model_name]
    if video_ids:
        cand_filters.append(
            Crop.video_pk.in_(select(Video.id).where(Video.video_id.in_(video_ids)))
        )
    if class_names:
        cand_filters.append(
            Crop.track_pk.in_(select(Track.id).where(Track.class_name.in_(class_names)))
        )

    cand = (
        select(
            Crop.id.label("crop_id"),
            Crop.track_pk.label("track_pk"),
            distance_expr.label("dist"),
        )
        .where(*cand_filters)
        .order_by(distance_expr.asc())
        .limit(n_cand)
        .cte("cand")
    )

    best = (
        select(cand.c.crop_id, cand.c.track_pk, cand.c.dist)
        .distinct(cand.c.track_pk)
        .order_by(cand.c.track_pk, cand.c.dist.asc())
        .cte("best")
    )

    stmt = (
        select(
            best.c.crop_id,
            Video.video_id,
            best.c.track_pk,
            Track.tracker_id,
            Track.class_name,
            Crop.frame_idx,
            Crop.timestamp_sec,
            Crop.bbox_xyxy,
            Video.width,
            Video.height,
            Track.first_timestamp_sec,
            Track.last_timestamp_sec,
            best.c.dist,
        )
        .select_from(best)
        .join(Crop, Crop.id == best.c.crop_id)
        .join(Track, Track.id == best.c.track_pk)
        .join(Video, Video.id == Crop.video_pk)
        .order_by(best.c.dist.asc())
        .limit(top_k)
    )
    return stmt


def search_similar_crops(
    query_vector: list[float] | np.ndarray,
    model_name: str,
    top_k: int = 5,
    video_ids: list[str] | None = None,
    class_names: list[str] | None = None,
    config_path: str | Path | None = None,
) -> list[dict]:
    """Two-stage cosine K-NN search: HNSW-friendly candidate retrieval, then the best
    (lowest-distance) crop per track among those candidates.

    Returns at most one result per track, ordered by similarity. ``model_name`` is
    required so results from different embedding models are never mixed.
    """
    vector = np.asarray(query_vector, dtype=float).tolist()

    search_cfg = _load_search_config(config_path)
    n_cand = compute_n_cand(top_k, search_cfg["candidates_factor"], search_cfg["max_candidates"])
    ef_search = min(int(n_cand), _MAX_EF_SEARCH)

    stmt = _build_statement(vector, model_name, top_k, n_cand, video_ids, class_names)

    with session_scope() as session:
        # set_config(..., true) scopes the setting to the current transaction, same
        # as SET LOCAL, without interpolating a value into the SQL text.
        session.execute(
            text("SELECT set_config('hnsw.ef_search', :v, true)"),
            {"v": str(ef_search)},
        )

        # Not every pgvector version supports iterative scans; isolate the attempt in
        # a savepoint so a failure here cannot abort the whole transaction.
        try:
            with session.begin_nested():
                session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
        except DBAPIError:
            logger.warning(
                "hnsw.iterative_scan is not supported by this pgvector version; continuing without it."
            )

        rows = session.execute(stmt).all()

        results: list[dict] = []
        for (
            crop_id,
            video_id,
            track_pk,
            tracker_id,
            class_name,
            frame_idx,
            timestamp_sec,
            bbox_xyxy,
            frame_w,
            frame_h,
            track_start_sec,
            track_end_sec,
            distance,
        ) in rows:
            results.append(
                {
                    "crop_id": crop_id,
                    "video_id": video_id,
                    "track_pk": track_pk,
                    "tracker_id": tracker_id,
                    "class_name": class_name,
                    "frame_idx": frame_idx,
                    "timestamp_sec": timestamp_sec,
                    "bbox_xyxy": bbox_xyxy,
                    "frame_w": frame_w,
                    "frame_h": frame_h,
                    "track_start_sec": track_start_sec,
                    "track_end_sec": track_end_sec,
                    "cosine_distance": float(distance),
                    "similarity_score": 1.0 - float(distance),
                }
            )
        return results
