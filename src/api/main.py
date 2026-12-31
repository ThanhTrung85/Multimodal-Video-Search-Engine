from __future__ import annotations

import logging
import mimetypes
import os
import re
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import func, select

from src.api.schemas import HealthResponse, SearchRequest, SearchResponse, VideoInfo
from src.db.database import init_db, session_scope
from src.db.models import Crop, Video
from src.db.search import search_similar_crops
from src.utils.config import (
    DEFAULT_CONFIG_PATH,
    REPO_ROOT,
    get_video_root,
    load_section,
    resolve_crop_path,
    resolve_video_path,
)
from src.vision.embedder import CLIPEmbedder

logger = logging.getLogger(__name__)

CHUNK_SIZE = 1024 * 1024  # 1 MB per streamed chunk
THUMBNAIL_CACHE_CONTROL = "public, max-age=3600"

# Global dictionary to hold loaded AI models
ai_models: dict[str, CLIPEmbedder] = {}


class RangeNotSatisfiableError(ValueError):
    """Raised by ``parse_range`` when the Range header is malformed or unsatisfiable (HTTP 416)."""


_DIGITS = re.compile(r"[0-9]+")


def parse_range(header: str, file_size: int) -> tuple[int, int] | None:
    """Parse a single ``Range: bytes=...`` header into an inclusive ``(start, end)`` pair.

    Supports ``bytes=a-b``, ``bytes=a-`` and ``bytes=-n``; the end is clamped to
    ``file_size - 1``. Returns ``None`` for a multi-range request (the caller then serves
    the full file with 200). Raises ``RangeNotSatisfiableError`` for a malformed header or
    when the start is at or beyond ``file_size``.
    """
    value = header.strip()
    unit, sep, spec = value.partition("=")
    if not sep or unit.strip().lower() != "bytes":
        raise RangeNotSatisfiableError(f"Unsupported Range header: {header!r}")
    spec = spec.strip()
    if "," in spec:
        return None

    first, sep, last = spec.partition("-")
    first, last = first.strip(), last.strip()
    if not sep or (first and not _DIGITS.fullmatch(first)) or (last and not _DIGITS.fullmatch(last)):
        raise RangeNotSatisfiableError(f"Malformed Range header: {header!r}")

    if first:
        start = int(first)
        if start >= file_size:
            raise RangeNotSatisfiableError("Range start is beyond the end of the file")
        if last:
            end = int(last)
            if end < start:
                raise RangeNotSatisfiableError("Range end is before range start")
            end = min(end, file_size - 1)
        else:
            end = file_size - 1
        return start, end

    if not last:
        raise RangeNotSatisfiableError(f"Malformed Range header: {header!r}")
    suffix = int(last)
    if suffix == 0 or file_size == 0:
        raise RangeNotSatisfiableError("Empty suffix range")
    return max(file_size - suffix, 0), file_size - 1


def _cors_origins() -> list[str]:
    """CORS origins from ``CORS_ORIGINS`` (comma-separated) or ``api.cors_origins`` in the config."""
    env_value = os.environ.get("CORS_ORIGINS")
    if env_value:
        return [origin.strip() for origin in env_value.split(",") if origin.strip()]
    cfg = load_section(DEFAULT_CONFIG_PATH, "api", {"cors_origins": []})
    return list(cfg.get("cors_origins") or [])


def _crops_root() -> Path:
    """Return the crop root (``tracker.output_dir``) as an absolute path."""
    cfg = load_section(DEFAULT_CONFIG_PATH, "tracker", {"output_dir": "data/crops"})
    root = Path(cfg["output_dir"])
    return root if root.is_absolute() else REPO_ROOT / root


def _models_in_db() -> dict[str, int]:
    """Count crop rows per ``embedding_model`` (read-only)."""
    with session_scope() as db:
        rows = db.execute(
            select(Crop.embedding_model, func.count()).group_by(Crop.embedding_model)
        ).all()
    return {model: int(count) for model, count in rows}


def _list_videos() -> list[dict]:
    """Public video metadata ordered by ``video_id`` (read-only; no file paths)."""
    with session_scope() as db:
        rows = db.execute(
            select(
                Video.video_id, Video.name, Video.duration_sec, Video.fps, Video.width, Video.height
            ).order_by(Video.video_id)
        ).all()
    return [dict(row._mapping) for row in rows]


def _lookup_video_file_path(video_id: str) -> str | None:
    with session_scope() as db:
        return db.execute(
            select(Video.file_path).where(Video.video_id == video_id)
        ).scalar_one_or_none()


def _lookup_crop_path(crop_id: int) -> str | None:
    with session_scope() as db:
        return db.execute(select(Crop.crop_path).where(Crop.id == crop_id)).scalar_one_or_none()


def _safe_file_under(path: Path, root: Path) -> Path | None:
    """Return the resolved ``path`` if it is an existing file inside ``root``, else ``None``."""
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        return None
    return resolved


def _iter_file(path: Path, start: int, length: int) -> Iterator[bytes]:
    with path.open("rb") as f:
        f.seek(start)
        remaining = length
        while remaining > 0:
            data = f.read(min(CHUNK_SIZE, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle: load AI models and init DB connection once on startup."""
    logger.info("Starting up: initializing database")
    init_db()  # Ensure DB and pgvector tables are ready

    logger.info("Loading CLIP embedder")
    embedder = CLIPEmbedder()
    ai_models["embedder"] = embedder

    try:
        models = _models_in_db()
    except Exception:
        logger.exception("Could not check embedding models stored in the database")
    else:
        for model, count in models.items():
            if model != embedder.model_name:
                logger.warning(
                    "Database has %d crop rows embedded with '%s', which differs from the "
                    "loaded model '%s'; they are excluded from search.",
                    count, model, embedder.model_name,
                )
    logger.info("API ready (embedding model: %s)", embedder.model_name)

    yield  # Server starts processing requests here

    logger.info("Shutting down: releasing models")
    ai_models.clear()

app = FastAPI(title="Multimodal Video Search Engine", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    embedder = ai_models.get("embedder")
    try:
        models = _models_in_db()
        db_ok = True
    except Exception:
        logger.exception("Health check: database query failed")
        models, db_ok = {}, False
    status = "ok" if embedder is not None and db_ok else "degraded"
    return HealthResponse(
        status=status,
        embedding_model=embedder.model_name if embedder is not None else None,
        db_ok=db_ok,
        models_in_db=models,
    )


@app.post("/api/search", response_model=SearchResponse)
def search_video_objects(request: SearchRequest):
    """Embed the text query with CLIP and run the two-stage K-NN search in PostgreSQL."""
    embedder = ai_models.get("embedder")
    if embedder is None:
        raise HTTPException(status_code=503, detail="Embedding model is not ready")

    try:
        query_vector = embedder.embed_text(request.query)
        results = search_similar_crops(
            query_vector=query_vector,
            model_name=embedder.model_name,
            top_k=request.top_k,
            video_ids=request.video_ids,
            class_names=request.class_names,
        )
    except Exception:
        logger.exception("Search failed for query %r", request.query)
        raise HTTPException(status_code=500, detail="Internal server error") from None

    for item in results:
        item["thumbnail_url"] = f"/api/crops/{item['crop_id']}/thumbnail"
    return SearchResponse(query=request.query, results=results)


@app.get("/api/crops/{crop_id}/thumbnail")
def crop_thumbnail(crop_id: int):
    """Serve a crop image by its DB id; the file must lie inside the crop root."""
    crop_path = _lookup_crop_path(crop_id)
    if crop_path is None:
        raise HTTPException(status_code=404, detail="Crop not found")

    root = _crops_root()
    path = _safe_file_under(resolve_crop_path(root, crop_path), root)
    if path is None:
        raise HTTPException(status_code=404, detail="Crop not found")
    return FileResponse(
        path, media_type="image/jpeg", headers={"Cache-Control": THUMBNAIL_CACHE_CONTROL}
    )


@app.get("/api/videos", response_model=list[VideoInfo])
def list_videos() -> list[VideoInfo]:
    """List indexed videos for the UI filter."""
    return [VideoInfo(**row) for row in _list_videos()]


@app.get("/api/videos/{video_id}/stream")
def stream_video(video_id: str, request: Request):
    """Stream a video file in 1 MB chunks, supporting single HTTP byte ranges (206/416)."""
    file_path = _lookup_video_file_path(video_id)
    if file_path is None:
        raise HTTPException(status_code=404, detail="Video not found")

    path = _safe_file_under(resolve_video_path(file_path), get_video_root())
    if path is None:
        raise HTTPException(status_code=404, detail="Video not found")

    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if path.suffix.lower() != ".mp4":
        logger.warning(
            "Streaming non-MP4 video '%s' (%s); browsers play H.264/MP4 most reliably.",
            video_id, media_type,
        )

    file_size = path.stat().st_size
    range_header = request.headers.get("Range")
    byte_range = None
    if range_header:
        try:
            byte_range = parse_range(range_header, file_size)
        except RangeNotSatisfiableError:
            return Response(
                status_code=416,
                headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
            )

    if byte_range is None:
        return StreamingResponse(
            _iter_file(path, 0, file_size),
            status_code=200,
            media_type=media_type,
            headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
        )

    start, end = byte_range
    length = end - start + 1
    return StreamingResponse(
        _iter_file(path, start, length),
        status_code=206,
        media_type=media_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(length),
        },
    )

