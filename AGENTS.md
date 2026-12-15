# AGENTS.md - Multimodal Video Search Engine

Rules, invariants and commands for AI coding assistants working in this repository.

This file holds the rules that stay stable. Volatile information lives elsewhere:

| File | Purpose |
|---|---|
| `AGENTS.md` (this file) | Rules, invariants, commands |
| `PROJECT_CONTEXT.md` | Background, architecture, data contracts, design decisions and rationale |
| `TASKS.md` | The authoritative backlog, execution order and acceptance criteria |

Source of truth: the **code** describes current behaviour; **`TASKS.md`** describes intended changes. If they disagree, follow `TASKS.md` for the change you were asked to make, and say so in your report. If this file disagrees with `TASKS.md`, `TASKS.md` wins and this file must be updated in the same commit (see section 7).

## 1. Project Overview

Natural-language object and moment retrieval across a local video library, as two pipelines:

1. **Offline ingestion:** `data/raw_videos/*` -> `src/vision/tracker.py` (YOLOv10s + ByteTrack, quality filters, interval sampling) -> crops + `metadata.jsonl` -> `src/vision/embedder.py` (CLIP ViT-B/32, 512-D, L2-normalized) -> `src/vision/embed_crops.py` + `src/db/ingest.py` (PostgreSQL 17 + `pgvector`, HNSW cosine index).
2. **Online search:** text query -> `POST /api/search` (CLIP text encoder preloaded in the FastAPI `lifespan`) -> `src/db/search.py` (cosine K-NN, best crop per track) -> `GET /api/videos/{video_id}/stream` (HTTP Range) -> `frontend/` (not started).

## 2. Repository Structure

```text
.
├── configs/vision.yaml        # tracker + embedder hyperparameters, paths, search/API settings
├── data/                      # [GIT IGNORED] raw_videos/, crops/, embeddings/, *.pt weights
├── docker/                    # docker-compose.yml, .env.example (never commit docker/.env)
├── docs/archive/              # historical phase journals; may be outdated, do not treat as truth
├── src/
│   ├── api/                   # main.py, schemas.py
│   ├── db/                    # database.py, models.py, ingest.py, search.py
│   ├── utils/config.py        # load_section, resolve_crop_path, DB URL helper
│   └── vision/                # tracker.py, embedder.py, embed_crops.py
├── tests/                     # pytest suite (markers: slow; db after TASKS group H)
├── scripts/                   # reset_db.py (user-only, destructive); [planned] check_search_vs_numpy.py, validate_outputs.py
├── eval/                      # [planned, TRACKED in git] evaluation queries and ground truth
├── notebooks/                 # [planned, Stage 3] baseline retrieval evaluation
├── frontend/                  # [planned, Stage 6] standalone UI, isolated from Python tooling
├── AGENTS.md  PROJECT_CONTEXT.md  TASKS.md  README.md  Makefile
├── pytest.ini  requirements.txt  requirements-dev.txt
├── PROJECT_PLAN.md            # partly outdated; prefer PROJECT_CONTEXT.md and TASKS.md
├── run_test_ingest.py         # LEGACY, slated for deletion (TASKS H1). Do not run: writes random vectors into the real DB
└── pipeline/                  # LEGACY duplicate of docs/archive, slated for deletion (TASKS C-5)
```

Stage numbering follows `PROJECT_CONTEXT.md` (Stage 0-8). In particular: baseline retrieval evaluation (FAISS/numpy, Recall@K) is **Stage 3**, quality improvements are Stage 7, README/Makefile/packaging are Stage 8.

## 3. Mandatory Conventions

- **Language of the code:** all Python/JS/TS code, docstrings, comments, log messages, API error messages and commit messages in English. `PROJECT_CONTEXT.md`, `TASKS.md` and files under `docs/` the user asked for may be Vietnamese.
- **Language with the user:** reply to the user in Vietnamese.
- **Imports and packages:** every directory under `src/` keeps an `__init__.py`; use absolute imports rooted at `src` (e.g. `from src.db.search import search_similar_crops`). Do not move or rename existing `src/` packages.
- **Config over constants:** model names, thresholds, paths and search/API settings are read from `configs/vision.yaml` via `load_section`, not hardcoded. Dimensions come from one constant (see invariant 1).
- **No fine-tuning pipelines** unless the user explicitly asks (zero-shot CLIP first; Stage 7 is optional).
- **Secrets and git hygiene:**
  - Never commit `docker/.env`, credentials, `data/`, `*.mp4`, `*.pt`, `*.npy`.
  - Never hardcode database credentials or other secrets in code, tests, docs or examples; `.env.example` holds placeholders only.
  - Never rewrite git history (`filter-repo`, force push).
  - Do not change pinned versions in `requirements.txt`. New dependencies need the user's approval unless `TASKS.md` lists them.
- **Honest reporting:** never invent metrics, benchmark numbers or test results. If a test or command could not be run (no GPU, DB or network), say so explicitly.
- **Frontend isolation:** the web UI lives in top-level `frontend/`, not inside `src/`.

## 4. Environment and Execution Rules

- Work inside the `video_rag` Conda environment (Python 3.10). Run all commands from the repository root.
- **Always use `python3 -m ...`.** Do not call bare `pytest` or `uvicorn`: the wrong interpreter on `PATH` lacks `torch`, `cv2` and project packages.
- **Docker Compose V2 only** (`docker compose`, with a space). The DB binds to `127.0.0.1` only.
- **Destructive operations are user-only.** Agents must never run `docker compose ... down -v`, `docker volume rm`, `scripts/reset_db.py`, or any command that drops/truncates data in the user's database, and must never rotate the database password. Ask the user to do it. (Postgres applies `POSTGRES_PASSWORD` only when the volume is first created, so a changed password needs the user to reset the DB or run `ALTER USER`.)
- **Ingestion writes to the real database.** `python3 -m src.vision.embed_crops` ingests into PostgreSQL unless `--no-db` is given. Until TASKS D2 lands, re-ingesting a video duplicates crop rows. Use `--no-db` unless the user asked to ingest, and ask before ingesting into the user's real DB.
- **Tests must never touch the real database.** DB tests use only a database whose name ends with `_test` (default `videorag_test`).

## 5. Architectural Invariants (do not break)

Each invariant is a rule that must hold after your change. "Gap" notes mark where the current code does not yet comply; the listed task closes it.

1. **CLIP preprocessing and embeddings (`src/vision/embedder.py`).**
   - Crops pass through `pad_to_square()` (neutral gray 128 padding) before CLIP, so tall/narrow crops are not center-cropped.
   - Image and text embeddings are `float32` and L2-normalized. Their dimension equals the DB vector column (512 for ViT-B/32); define it once (`EMBEDDING_DIM`, TASKS C3) and do not repeat the literal elsewhere.
   - Text queries are truncated to 77 tokens.

2. **Alignment of embeddings and metadata (`embedder.py`, `embed_crops.py`).**
   - Use `embed_images_with_indices(paths, batch_size) -> (embeddings, valid_indices)`; keep only `records[i] for i in valid_indices`. Never depend on state stored on the embedder object. (`_last_valid_indices` no longer exists.)
   - A mismatch between `embeddings.shape[0]` and the number of valid records raises `RuntimeError`.
   - Gap: when no crop embeds successfully, `embed_video` logs an error and returns, so the process exits 0 (TASKS C-1 makes it raise).

3. **Ingestion and ORM consistency (`src/db/models.py`, `ingest.py`, `embed_crops.py`).**
   - Dicts passed to `insert(...)` contain only keys that exist as columns on the model (extra keys raise `CompileError: Unconsumed column names`).
   - Re-ingesting the same video must leave row counts unchanged: upsert `videos` (`ON CONFLICT DO UPDATE`), delete that video's tracks and crops, re-insert them, all in **one transaction** (TASKS D1-D2).
   - Every crop row records `embedding_model`, and search only compares vectors of the same model.
   - Naming: `*_pk` columns are database foreign keys; `video_id` (string) and `tracker_id` are external IDs (TASKS C).
   - Gap: `videos`/`tracks` use `DO NOTHING`, crops are inserted without a uniqueness constraint (duplicates on re-run), and column names still use the old `video_id`/`track_id` meanings (TASKS C, D).

4. **Search (`src/db/search.py`).**
   - Return at most one result per track: the crop with the smallest cosine distance; `similarity_score = 1.0 - cosine_distance`.
   - Candidate retrieval must be `ORDER BY embedding <=> :q LIMIT :n_cand` so the HNSW index can be used; deduplicate per track (`DISTINCT ON`) over that candidate set only, then order by distance and apply `LIMIT top_k`. Never run `DISTINCT ON` or an ordering by track over the whole `crops` table.
   - Filter by `embedding_model`; optional filters on `video_ids` and `class_names`.
   - Gap: current code deduplicates first and cannot use the HNSW index (TASKS E1).

5. **API (`src/api/main.py`).**
   - `CLIPEmbedder` loads once in the `lifespan` context (`ai_models["embedder"]`), never per request.
   - Endpoints that do blocking work (CLIP inference, synchronous SQLAlchemy, file I/O) are plain `def`, not `async def` (TASKS F1).
   - Streaming: parse `Range` with a pure helper (`parse_range`); return 206 with `Content-Range`, `Accept-Ranges`, `Content-Length`; 416 for unsatisfiable ranges; stream in chunks and never read a whole file into memory.
   - Never expose filesystem paths in responses; serve crop images through `GET /api/crops/{crop_id}/thumbnail` (not a `StaticFiles` mount of `data/crops`), with a path-traversal guard.
   - Do not return `str(exception)` to clients; log with `logger.exception`.

6. **Configuration and secrets (`src/utils/config.py`).**
   - The database URL comes from the environment (`DATABASE_URL`, or `POSTGRES_*` loaded from `docker/.env`); there is no default password and a missing variable raises a clear error. The SQLAlchemy engine is created lazily and sessions use `session_scope()` (TASKS B1-B2).
   - `EMBEDDING_DIM` lives in `src/utils/config.py`; `docker/.env` is located from the repo root and loaded with `override=False`.

7. **Data contracts.**
   - `crop_path` is stored relative to the crop root (`tracker.output_dir`); resolve with `resolve_crop_path`.
   - `bbox_xyxy` is in original-frame pixel coordinates, before padding. `timestamp_sec = frame_idx / fps`, where `frame_idx` is the true video frame index (also when `vid_stride > 1`).
   - Each video gets a fresh YOLO instance so ByteTrack state never leaks between videos.
   - Track spans (`tracks.jsonl`) are computed from all detections, not only saved crops; `manifest.json` records the run (fps, frame size, frames read, weights, config, git commit) next to `metadata.jsonl`.

## 6. Verification Commands

Run what is relevant to the layer you changed.

```bash
# Fast tests (default: slow and db tests excluded via pytest.ini)
python3 -m pytest -q

# CLIP-backed tests (downloads the model on first run)
python3 -m pytest -q -m slow

# Database tests (after TASKS group H; needs the Postgres container and a *_test database)
python3 -m pytest -q -m db

# DB container health
docker compose -f docker/docker-compose.yml ps

# Start the API (loopback only)
python3 -m uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000

# Search
curl -X POST "http://localhost:8000/api/search" \
     -H "Content-Type: application/json" \
     -d '{"query": "a person walking", "top_k": 5}'

# Range streaming. Use GET and dump headers: `curl -I` sends HEAD, which the route does not support.
curl -s -D - -o /dev/null -H "Range: bytes=0-1023" "http://localhost:8000/api/videos/<video_id>/stream"   # expect 206, Content-Length: 1024
curl -s -D - -o /dev/null -H "Range: bytes=999999999999-" "http://localhost:8000/api/videos/<video_id>/stream"   # expect 416 after TASKS F4

# Local embedding only (no DB writes)
python3 -m src.vision.embed_crops --all --no-db
```

## 7. Working Guidelines

- Before editing, read the module and its tests/schemas to keep interfaces compatible (especially `video_info`, `tracks_data`, `crops_data` and the Pydantic schemas).
- Before changing code for a task, summarize your plan to the user. If something is unclear, ask instead of guessing.
- Work task group by task group (see `TASKS.md`): one small commit per group on a dedicated branch, run the relevant tests, then **stop and report** before the next group. The report lists files changed per group, the result of each acceptance criterion with the command used, what could not be done and why, and any deviation from the task.
- After changing `src/vision/`: `python3 -m pytest -q`. After changing `src/db/` or `src/api/`: DB tests (`-m db`) once they exist, and the `curl` checks above against a running server.
- If a change alters an invariant in section 5, update this file in the same commit.
- Keep diffs focused. Do not refactor outside the current task.
- Actions reserved for the user: rotating the DB password, resetting the DB, deleting test data, deciding what to do with git history or whether `PROJECT_PLAN.md` stays tracked, choosing and downloading datasets, labeling evaluation queries, choosing `blur_var_min`.

## 8. Where the Work Stands

Do not record progress here. See `TASKS.md` for the backlog and execution order (B -> A -> C -> D -> E -> F -> H -> G, then Stage 3 evaluation, Stage 6, Stage 7, Stage 8) and `PROJECT_CONTEXT.md` for the stage table.