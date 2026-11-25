# AGENTS.md - Multimodal Video Search Engine

This file provides repository context, engineering conventions, architectural invariants, and verification commands for AI coding assistants working in this repository.

## 1. Project Overview

**Multimodal Video Search Engine** enables natural-language object and moment retrieval across a local video library. It follows a two-pipeline architecture:

1. **Offline Ingestion Pipeline**
   `data/raw_videos/*.mp4` -> `src/vision/tracker.py` (YOLOv10s + ByteTrack + smart quality filters + interval sampling) -> `src/vision/embedder.py` (OpenAI CLIP ViT-B/32, 512-D L2-normalized embeddings) -> `src/vision/embed_crops.py` + `src/db/ingest.py` (PostgreSQL 17 + `pgvector` HNSW index).
2. **Online Search & Streaming Pipeline**
   Text query -> `src/api/main.py` (`POST /api/search`, preloaded CLIP text encoder via FastAPI `lifespan`) -> `src/db/search.py` (K-NN cosine search `<=>` with `DISTINCT ON (track_id)` deduplication) -> `GET /api/videos/{video_id}/stream` (HTTP 206 Partial Content byte-range streaming) -> `frontend/` (Stage 6, upcoming).

## 2. Repository Structure

```text
Multimodal-Video-Search-Engine/
├── configs/
│   └── vision.yaml               # CV tracker & CLIP embedder hyperparameters
├── data/                         # [GIT IGNORED] Local videos, crops, embeddings, *.pt weights
│   ├── raw_videos/
│   ├── crops/                    # {video_id}/{track_id}/f{frame:06d}.jpg + metadata.jsonl
│   └── embeddings/               # {video_id}.npy + {video_id}_meta.jsonl
├── docker/
│   ├── docker-compose.yml        # PostgreSQL 17 + pgvector (container: video_rag_db)
│   └── .env.example              # Template for docker/.env (never commit docker/.env)
├── docs/
│   └── archive/                  # Phase progress journals (phase_1.md, phase_2.md, phase_3.md)
├── notebooks/                    # Planned Stage 7 FAISS vs pgvector benchmarks
├── src/
│   ├── __init__.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py               # FastAPI app, lifespan CLIP loader, /api/search, /stream
│   │   └── schemas.py            # Pydantic request/response models
│   ├── db/
│   │   ├── __init__.py
│   │   ├── database.py           # SQLAlchemy engine, SessionLocal, init_db()
│   │   ├── models.py             # ORM: Video -> Track -> Crop (Vector(512) + HNSW index)
│   │   ├── ingest.py             # Idempotent PostgreSQL UPSERT pipeline
│   │   └── search.py             # Deduplicated K-NN cosine distance search
│   ├── utils/
│   │   ├── __init__.py
│   │   └── config.py             # Environment/DB URL configuration
│   └── vision/
│       ├── __init__.py
│       ├── tracker.py            # YOLOv10s + ByteTrack + blur/edge/size filters + sampling
│       ├── embedder.py           # pad_to_square() + CLIPEmbedder (image & text 512-D)
│       └── embed_crops.py        # Batch CLI: embed crops, save .npy, ingest into PostgreSQL
├── tests/                        # 37 passing unit tests for Stage 1-3 CV pipeline
├── frontend/                     # [TODO - Stage 6] Standalone UI (React/Next.js or HTML/JS)
├── Makefile                      # [TODO - Stage 7] Task automation shortcuts
├── PROJECT_PLAN.md               # Full Stage 0-7 project specification
├── README.md                     # [TODO - Stage 7] Portfolio documentation
├── requirements.txt              # Python dependencies
└── run_test_ingest.py            # Standalone DB ingestion smoke test
```

## 3. Mandatory Coding Conventions

- **English-Only Codebase:** All Python/JS/TS code, docstrings, inline comments, log messages, `print()` statements, API error messages, and Git commit messages **MUST** be written in clean English. (Only Vietnamese docs explicitly requested by the user inside `docs/` may use Vietnamese with English technical terms.)
- **Package & Import Discipline:**
  - Every directory under `src/` must retain an `__init__.py`.
  - Use absolute package imports rooted at `src` (e.g., `from src.db.search import search_similar_crops`).
- **Preserve Monorepo Layout:** Do not move or rename existing `src/` packages. Place the Stage 6 web UI inside a separate top-level `frontend/` directory to isolate Node/JS tooling from Python.
- **Zero-Shot Pre-trained Architecture:** Do not add fine-tuning pipelines unless explicitly requested. Model names, thresholds, and paths must remain configurable via `configs/vision.yaml` rather than hardcoded.
- **Git & Security Hygiene:** Never commit `docker/.env`, credentials, `data/`, `*.mp4`, `*.pt`, or `.npy` files.

## 4. Environment & Execution Rules (Critical)

- **Conda Environment:** Always work inside the `video_rag` Conda environment (Python 3.10).
- **Always Use `python3 -m`:** Do **NOT** invoke bare `pytest` or `uvicorn` binaries directly, as the OS default `/usr/bin/python3` lacks `torch`, `cv2`, and project packages. Always run:
  - `python3 -m pytest -v tests/`
  - `python3 -m uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000`
  - `python3 -m src.vision.embed_crops --all`
- **Docker Compose V2:** Always use `docker compose` (with a space), never legacy `docker-compose`.
  - Start DB: `docker compose -f docker/docker-compose.yml up -d`
  - Check health: `docker compose -f docker/docker-compose.yml ps`
  - Note: If PostgreSQL credentials in `docker/.env` change after initialization, reset volumes with `docker compose -f docker/docker-compose.yml down -v`.

## 5. Architectural Invariants (Do Not Break)

1. **CLIP Preprocessing & Embeddings (`src/vision/embedder.py`):**
   - Crop images must pass through `pad_to_square()` (gray RGB `128` padding) before CLIP encoding to preserve aspect ratio.
   - All image and text embeddings must be `float32`, 512-D, and L2-normalized ($\|v\|_2 \approx 1.0$).
2. **Metadata-to-Vector Index Alignment (`src/vision/embed_crops.py`):**
   - Always filter `valid_records` using `embedder._last_valid_indices` and assert `embeddings.shape[0] == len(valid_records)` so corrupt/unreadable crops never misalign embeddings with metadata.
3. **Strict ORM Column Matching (`src/db/models.py` <-> `src/db/ingest.py` <-> `src/vision/embed_crops.py`):**
   - Dictionaries passed into PostgreSQL `pg_insert(...).values(...)` must only include keys that exist as columns on the corresponding SQLAlchemy model. Extra keys cause `sqlalchemy.exc.CompileError: Unconsumed column names`.
   - Keep `ingest_video_data()` idempotent via `ON CONFLICT DO UPDATE` (UPSERT) inside a single transaction.
4. **Track-Level Deduplication in Search (`src/db/search.py`):**
   - `search_similar_crops()` must deduplicate results per `track_id` (`DISTINCT ON (track_id)`) in an inner subquery ordered by cosine distance (`<=>`), then sort by distance ascending and apply `LIMIT top_k` in the outer query, returning `similarity_score = 1.0 - cosine_distance`.
5. **FastAPI Model Lifespan & HTTP 206 Streaming (`src/api/main.py`):**
   - `CLIPEmbedder` must be loaded once inside the FastAPI `lifespan` context manager (stored in `ai_models["embedder"]`), never instantiated per request.
   - `GET /api/videos/{video_id}/stream` must parse the `Range` header and return HTTP `206 Partial Content` (`Content-Range`, `Accept-Ranges`, `Content-Length`) via `StreamingResponse` in chunks so the browser can seek instantly.

## 6. Common Verification Commands

Run these checks after modifying code in the relevant layer:

```bash
# 1. Verify Phase 1 CV unit tests (expected: 37 passed)
python3 -m pytest -v tests/

# 2. Verify PostgreSQL + pgvector container health
docker compose -f docker/docker-compose.yml ps

# 3. Smoke-test idempotent DB ingestion
python3 run_test_ingest.py

# 4. Run batch CLIP embedding + PostgreSQL ingestion for all tracked videos
python3 -m src.vision.embed_crops --all

# 5. Start FastAPI backend server
python3 -m uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# 6. Verify semantic search API
curl -X POST "http://localhost:8000/api/search" \
     -H "Content-Type: application/json" \
     -d '{"query": "a person walking", "top_k": 5}'

# 7. Verify HTTP 206 Partial Content video streaming
curl -I -H "Range: bytes=0-1023" "http://localhost:8000/api/videos/<video_id>/stream"
```

## 7. Current Progress & Upcoming Priorities

- **Completed:** Stages 0 through 5 (Docker pgvector, YOLOv10s + ByteTrack tracker, CLIP embedder, 37 passing tests, idempotent DB ingestion, HNSW deduplicated K-NN search, FastAPI search & streaming endpoints).
- **Immediate Next Tasks:**
  1. **Backend Polish (`src/api/main.py`):** Mount `StaticFiles` at `/static/crops` serving `data/crops` so the frontend can display crop thumbnails, and verify HTTP 206 streaming against an ingested video ID.
  2. **Stage 6 (Frontend):** Build `frontend/` with a text search bar, result cards (crop thumbnail, class label, similarity %, timestamp), and a `<video>` player that seeks to `timestamp_sec` with scaled `bbox_xyxy` canvas/SVG overlay.
  3. **Stage 7 (MLOps & Portfolio Polish):** Populate `Makefile`, add FAISS vs `pgvector` HNSW Recall@K/latency benchmarks in `notebooks/`, update `requirements.txt`, and write `README.md`.

## 8. Agent Working Guidelines

- Before editing a file, read the relevant module and its corresponding tests or schemas to ensure interface compatibility (especially `video_info` / `crops_data` dicts and Pydantic schemas).
- After modifying `src/vision/`, always run `python3 -m pytest -v tests/`.
- After modifying `src/db/` or `src/api/`, verify with `run_test_ingest.py` or `curl` against a running `uvicorn` server.
- Keep diffs focused and minimal; avoid unsolicited refactors outside the user's current stage.