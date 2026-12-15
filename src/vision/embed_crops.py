"""Batch-embed all crops for one or more videos and ingest into PostgreSQL.

Reads ``metadata.jsonl`` (and ``tracks.jsonl`` / ``manifest.json``) produced by the
tracker, runs CLIP image encoding in batches, persists the result locally as:

- ``data/embeddings/{video_id}.npy``       – float32 (N, D)
- ``data/embeddings/{video_id}_meta.jsonl`` – matching metadata rows

And ingests the video, tracks and crop embeddings into PostgreSQL + pgvector.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.db.ingest import ingest_video_data
from src.utils.config import get_video_root, resolve_crop_path, video_path_for_storage
from src.vision.embedder import CLIPEmbedder, load_embedder_config
from src.vision.tracker import load_config

logger = logging.getLogger(__name__)

_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


# ── Video info ───────────────────────────────────────────────────────────────

def read_manifest(video_dir: Path) -> dict | None:
    """Return the parsed ``manifest.json`` of a crop directory, or None if absent."""
    manifest_path = video_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    with open(manifest_path, encoding="utf-8") as f:
        return json.load(f)


def find_video_file(video_path: str | Path | None, video_id: str, video_root: str | Path) -> Path | None:
    """Locate the source video file at ingest time.

    With *video_path* (from the manifest) the candidates are, in order: the path as
    given (relative to the current directory), then under *video_root* (as given, then
    by file name only). Without it, ``{video_root}/{video_id}`` plus a known extension.
    """
    root = Path(video_root)
    candidates: list[Path] = []
    if video_path:
        given = Path(video_path)
        candidates.append(given)
        if not given.is_absolute():
            candidates.append(root / given)
            candidates.append(root / given.name)
    else:
        candidates.extend(root / f"{video_id}{ext}" for ext in _VIDEO_EXTENSIONS)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _probe_video(video_path: Path) -> dict[str, Any]:
    """Read fps, size, frame count and duration from the file (used when there is no manifest)."""
    info: dict[str, Any] = {"fps": None, "width": None, "height": None, "n_frames": None, "duration_sec": None}
    cap = cv2.VideoCapture(str(video_path))
    try:
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or None
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            info["fps"] = fps
            info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or None
            info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or None
            info["n_frames"] = frame_count or None
            if fps and frame_count > 0:
                info["duration_sec"] = round(frame_count / fps, 2)
    finally:
        cap.release()
    return info


def _build_video_info(
    video_id: str,
    crops_dir: str | Path = "data/crops",
    video_root: str | Path | None = None,
    allow_missing_video: bool = False,
) -> dict:
    """Build the ``video_info`` dict for ingestion.

    Values come from ``manifest.json`` in the crop directory. Only without a manifest
    is the file guessed from *video_id* (with a WARNING) and probed with OpenCV.
    Raises ``FileNotFoundError`` if the video file cannot be found, unless
    *allow_missing_video* is set.
    """
    root = Path(video_root) if video_root is not None else get_video_root()
    manifest = read_manifest(Path(crops_dir) / video_id)

    if manifest is not None:
        declared = manifest.get("video_path")
        video_path = find_video_file(declared, video_id, root)
        details: dict[str, Any] = {
            "fps": manifest.get("fps"),
            "width": manifest.get("frame_w"),
            "height": manifest.get("frame_h"),
            "n_frames": manifest.get("n_frames"),
            "duration_sec": manifest.get("duration_sec"),
        }
        if video_path is None:
            if not allow_missing_video:
                raise FileNotFoundError(
                    f"Video file for '{video_id}' not found (manifest video_path={declared!r}, "
                    f"video_root={str(root)!r}). Pass --allow-missing-video to ingest anyway."
                )
            logger.warning("Video file for '%s' not found; ingesting with the manifest path %r", video_id, declared)
            video_path = Path(declared) if declared else root / f"{video_id}.mp4"
    else:
        logger.warning(
            "No manifest.json for video '%s'; guessing the video file from its id and probing it.", video_id
        )
        video_path = find_video_file(None, video_id, root)
        if video_path is None:
            if not allow_missing_video:
                raise FileNotFoundError(
                    f"Video file for '{video_id}' not found under {str(root)!r} and there is no manifest.json. "
                    "Pass --allow-missing-video to ingest anyway."
                )
            logger.warning("Video file for '%s' not found; ingesting without video details.", video_id)
            video_path = root / f"{video_id}.mp4"
            details = {"fps": None, "width": None, "height": None, "n_frames": None, "duration_sec": None}
        else:
            details = _probe_video(video_path)

    return {
        "video_id": video_id,
        "name": video_path.name,
        "file_path": video_path_for_storage(video_path),
        **details,
    }


# ── Tracks ───────────────────────────────────────────────────────────────────

def tracks_from_file(tracks_path: Path) -> list[dict]:
    """Map ``tracks.jsonl`` rows to the ``tracks_data`` format used by ingestion."""
    tracks: list[dict] = []
    with open(tracks_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tracks.append(
                {
                    "tracker_id": row["track_id"],
                    "class_name": row["class_name"],
                    "start_frame": row["first_frame"],
                    "end_frame": row["last_frame"],
                    "first_timestamp_sec": row["first_timestamp_sec"],
                    "last_timestamp_sec": row["last_timestamp_sec"],
                    "n_detections": row["n_detections"],
                }
            )
    return tracks


def derive_tracks_from_crops(records: list[dict]) -> list[dict]:
    """Approximate ``tracks_data`` from crop records (used when ``tracks.jsonl`` is missing).

    The class is the most frequent one (ties go to the one seen first), the span is
    the first/last saved crop, and ``n_detections`` is the number of crops.
    """
    by_track: dict[int, list[dict]] = {}
    for rec in records:
        by_track.setdefault(rec["track_id"], []).append(rec)

    tracks: list[dict] = []
    for tracker_id in sorted(by_track):
        recs = sorted(by_track[tracker_id], key=lambda r: r["frame_idx"])
        class_name = Counter(r["class_name"] for r in by_track[tracker_id]).most_common(1)[0][0]
        tracks.append(
            {
                "tracker_id": tracker_id,
                "class_name": class_name,
                "start_frame": recs[0]["frame_idx"],
                "end_frame": recs[-1]["frame_idx"],
                "first_timestamp_sec": recs[0]["timestamp_sec"],
                "last_timestamp_sec": recs[-1]["timestamp_sec"],
                "n_detections": len(recs),
            }
        )
    return tracks


def load_tracks_data(video_dir: Path, records: list[dict]) -> list[dict]:
    """Read ``tracks.jsonl``; derive the tracks from the crops (with a WARNING) if it is missing."""
    tracks_path = video_dir / "tracks.jsonl"
    if tracks_path.exists():
        return tracks_from_file(tracks_path)
    logger.warning(
        "%s not found; deriving tracks from crops. start/end frame and timestamps are the first/last "
        "saved crop and n_detections is the number of crops, so these values are APPROXIMATE.",
        tracks_path,
    )
    return derive_tracks_from_crops(records)


def build_crops_data(records: list[dict], embeddings: np.ndarray) -> list[dict]:
    """Combine valid metadata records and their embeddings into ``crops_data``."""
    crops: list[dict] = []
    for rec, emb in zip(records, embeddings):
        crops.append(
            {
                "track_id": rec["track_id"],
                "frame_idx": rec["frame_idx"],
                "timestamp_sec": rec["timestamp_sec"],
                "bbox_xyxy": rec["bbox_xyxy"],
                "conf": rec["conf"],
                "blur_score": rec.get("blur_score"),
                "crop_path": rec["crop_path"],
                "embedding": emb.tolist(),
            }
        )
    return crops


def check_crop_path_format(records: list[dict], crop_root: Path, video_id: str) -> None:
    """Fail with a clear message for old metadata whose ``crop_path`` is not relative to the crop root."""
    first = records[0]["crop_path"]
    if not resolve_crop_path(crop_root, first).exists() and Path(first).exists():
        raise ValueError(
            f"metadata.jsonl of video '{video_id}' uses the old crop_path format ({first!r} is not relative "
            f"to {str(crop_root)!r}). Re-run the tracker for this video."
        )


# ── Embedding ────────────────────────────────────────────────────────────────

def embed_video(
    video_id: str,
    embedder: CLIPEmbedder,
    crops_dir: str = "data/crops",
    output_dir: str = "data/embeddings",
    video_root: str | Path | None = None,
    batch_size: int = 64,
    ingest_db: bool = True,
    allow_missing_video: bool = False,
) -> None:
    """Embed all crops for a single video, write .npy + _meta.jsonl, and ingest into DB."""
    video_dir = Path(crops_dir) / video_id
    meta_path = video_dir / "metadata.jsonl"
    if not meta_path.exists():
        logger.error("metadata.jsonl not found: %s", meta_path)
        return

    # ── Read metadata ────────────────────────────────────────────────────
    records: list[dict] = []
    with open(meta_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        logger.warning("No records in %s – nothing to embed", meta_path)
        return

    crop_root = Path(crops_dir)
    check_crop_path_format(records, crop_root, video_id)

    # Fail fast (before the slow embedding step) if the video cannot be described.
    video_info = None
    tracks_data: list[dict] = []
    if ingest_db:
        video_info = _build_video_info(video_id, crops_dir, video_root, allow_missing_video)
        tracks_data = load_tracks_data(video_dir, records)

    crop_paths = [str(resolve_crop_path(crop_root, r["crop_path"])) for r in records]
    logger.info("Embedding %d crops for video '%s' …", len(crop_paths), video_id)

    # ── Embed ────────────────────────────────────────────────────────────
    embeddings, valid_idx = embedder.embed_images_with_indices(crop_paths, batch_size=batch_size)

    # Keep only records whose images loaded successfully
    valid_records = [records[i] for i in valid_idx]

    if not valid_idx:
        logger.error(
            "No valid crop embeddings for video '%s' from %s; skipping output files.",
            video_id,
            meta_path,
        )
        return

    if embeddings.shape[0] != len(valid_records):
        raise RuntimeError(
            f"Mismatch: {embeddings.shape[0]} embeddings vs {len(valid_records)} valid records"
        )

    skipped = len(records) - len(valid_records)
    if skipped:
        logger.warning("Skipped %d crops that failed to load", skipped)

    # ── Persist locally (.npy + _meta.jsonl) ─────────────────────────────
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    npy_path = out / f"{video_id}.npy"
    np.save(npy_path, embeddings)

    meta_out_path = out / f"{video_id}_meta.jsonl"
    with open(meta_out_path, "w") as f:
        for rec in valid_records:
            rec_out = dict(rec)
            rec_out["model_name"] = embedder.model_name
            f.write(json.dumps(rec_out) + "\n")

    logger.info(
        "Saved %d embeddings → %s  (%s)",
        embeddings.shape[0], npy_path, meta_out_path,
    )

    # ── Ingest into PostgreSQL (pgvector) ────────────────────────────────
    if ingest_db and video_info is not None:
        logger.info("Ingesting %d embedded crops for video '%s' into PostgreSQL …", len(valid_records), video_id)
        try:
            ingest_video_data(
                video_info=video_info,
                tracks_data=tracks_data,
                crops_data=build_crops_data(valid_records, embeddings),
                embedding_model=embedder.model_name,
            )
            logger.info("Database ingestion completed for video '%s'.", video_id)
        except Exception as exc:
            logger.error("Failed to ingest video '%s' into PostgreSQL: %s", video_id, exc)
            raise


def _discover_video_ids(crops_dir: str = "data/crops") -> list[str]:
    """Return video IDs by listing subdirectories that contain metadata.jsonl."""
    base = Path(crops_dir)
    if not base.exists():
        return []
    return sorted(
        d.name for d in base.iterdir()
        if d.is_dir() and (d / "metadata.jsonl").exists()
    )


# ── CLI ──────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch-embed crops, save .npy + metadata, and ingest into DB.")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--video-id", help="Embed crops for a single video ID.")
    group.add_argument("--all", action="store_true", help="Embed crops for all discovered videos.")
    p.add_argument("--config", default="configs/vision.yaml", help="Path to vision.yaml.")
    p.add_argument("--no-db", action="store_true", help="Skip PostgreSQL ingestion and only write local files.")
    p.add_argument(
        "--allow-missing-video",
        action="store_true",
        help="Ingest even if the source video file cannot be found.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s")

    tracker_cfg = load_config(args.config)
    cfg = load_embedder_config(args.config)
    embedder = CLIPEmbedder(config_path=args.config)
    crops_dir = tracker_cfg["output_dir"]
    video_root = get_video_root(args.config)

    if args.all:
        video_ids = _discover_video_ids(crops_dir)
        if not video_ids:
            logger.warning("No videos with metadata.jsonl found in %s", crops_dir)
            return
        logger.info("Discovered %d video(s): %s", len(video_ids), video_ids)
    else:
        video_ids = [args.video_id]

    had_error = False
    for vid in video_ids:
        try:
            embed_video(
                video_id=vid,
                embedder=embedder,
                crops_dir=crops_dir,
                output_dir=cfg["output_dir"],
                video_root=video_root,
                batch_size=cfg["batch_size"],
                ingest_db=not args.no_db,
                allow_missing_video=args.allow_missing_video,
            )
        except Exception as exc:
            logger.exception("Failed to process video '%s': %s", vid, exc)
            had_error = True

    if had_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
