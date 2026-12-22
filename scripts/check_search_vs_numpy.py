"""Compare pgvector two-stage search against a numpy brute-force baseline.

Read-only against the real database: only SELECT / EXPLAIN / SET LOCAL are issued
(no INSERT, DELETE, or DDL). Loads local ``.npy`` + ``_meta.jsonl`` embeddings written
by ``embed_crops`` and the live ``search_similar_crops`` to compute overlap@5 per
query at the track level.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
from sqlalchemy import text
from sqlalchemy.dialects import postgresql

from src.db.database import session_scope
from src.db.search import _build_statement, _load_search_config, compute_n_cand
from src.vision.embedder import CLIPEmbedder, load_embedder_config

logger = logging.getLogger(__name__)

DEFAULT_QUERIES = [
    "a person walking",
    "a motorcycle",
    "a person riding a motorcycle",
    "a person wearing yellow clothes",
    "a car",
    "a bus",
    "a truck",
    "a bicycle",
    "a man in a yellow jacket riding a motorcycle",
    "two men riding a motorcycle",
    "a red motorcycle",
    "a person wearing a helmet",
]


def load_local_embeddings(embeddings_dir: Path, video_id: str) -> tuple[np.ndarray, list[dict]]:
    """Load the ``.npy`` + ``_meta.jsonl`` pair written by ``embed_crops`` for one video."""
    npy_path = embeddings_dir / f"{video_id}.npy"
    meta_path = embeddings_dir / f"{video_id}_meta.jsonl"
    if not npy_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Missing local embeddings for video '{video_id}' under {embeddings_dir}")

    embeddings = np.load(npy_path)
    records: list[dict] = []
    with open(meta_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if embeddings.shape[0] != len(records):
        raise RuntimeError(
            f"Mismatch for '{video_id}': {embeddings.shape[0]} embeddings vs {len(records)} meta rows"
        )
    return embeddings, records


def numpy_top_tracks(
    embeddings: np.ndarray,
    records: list[dict],
    video_id: str,
    text_vec: np.ndarray,
    top_k: int = 5,
) -> list[tuple[str, int]]:
    """Return the top-K (video_id, tracker_id) pairs ranked by best-crop cosine similarity.

    Embeddings and text_vec are assumed L2-normalized, so the dot product is the
    cosine similarity. The best (max-similarity) crop represents each track.
    """
    scores = embeddings @ text_vec
    best_per_track: dict[int, float] = {}
    for rec, score in zip(records, scores):
        tracker_id = rec["track_id"]
        if tracker_id not in best_per_track or score > best_per_track[tracker_id]:
            best_per_track[tracker_id] = float(score)

    ranked = sorted(best_per_track.items(), key=lambda kv: kv[1], reverse=True)
    return [(video_id, tracker_id) for tracker_id, _score in ranked[:top_k]]


def pgvector_top_tracks(
    text_vec: np.ndarray,
    model_name: str,
    video_ids: list[str],
    top_k: int = 5,
) -> list[tuple[str, int]]:
    from src.db.search import search_similar_crops

    results = search_similar_crops(
        query_vector=text_vec,
        model_name=model_name,
        top_k=top_k,
        video_ids=video_ids,
    )
    return [(r["video_id"], r["tracker_id"]) for r in results]


def overlap_at_k(a: list[tuple[str, int]], b: list[tuple[str, int]]) -> float:
    if not a and not b:
        return 1.0
    set_a, set_b = set(a), set(b)
    k = max(len(set_a), 1)
    return len(set_a & set_b) / k


def run_explain(model_name: str, video_ids: list[str], top_k: int = 5) -> None:
    """Print EXPLAIN (ANALYZE, BUFFERS) for the candidate query with seqscan disabled.

    Disabling sequential scan is restricted to this diagnostic script so we can see
    whether the planner is even capable of choosing the HNSW index; on a small table
    it may still prefer a different plan once seqscan is re-enabled for real traffic.
    """
    search_cfg = _load_search_config()
    n_cand = compute_n_cand(top_k, search_cfg["candidates_factor"], search_cfg["max_candidates"])
    stmt = _build_statement(
        query_vector=[0.0] * 512,
        model_name=model_name,
        top_k=top_k,
        n_cand=n_cand,
        video_ids=video_ids,
        class_names=None,
    )
    compiled_sql = stmt.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True})

    with session_scope() as session:
        with session.begin_nested():
            session.execute(text("SET LOCAL enable_seqscan = off"))
            explain_sql = f"EXPLAIN (ANALYZE, BUFFERS) {compiled_sql}"
            rows = session.execute(text(explain_sql)).all()
            print("\n--- EXPLAIN (ANALYZE, BUFFERS), enable_seqscan=off (this script only) ---")
            for (line,) in rows:
                print(line)
            if not any("Index Scan" in line for (line,) in rows):
                print(
                    "\nNote: no Index Scan appeared. With a small crops table the planner's own cost "
                    "model may prefer a sequential scan even with enable_seqscan=off overridden only "
                    "for the candidate ORDER BY/LIMIT; this does not necessarily mean the HNSW index "
                    "is unusable on a larger dataset."
                )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare pgvector search against a numpy baseline.")
    p.add_argument("--video-id", default="test2", help="Video ID to compare (default: test2).")
    p.add_argument("--config", default="configs/vision.yaml", help="Path to vision.yaml.")
    p.add_argument("--top-k", type=int, default=5, help="K for overlap@K (default: 5).")
    p.add_argument("--explain", action="store_true", help="Print EXPLAIN (ANALYZE, BUFFERS) and exit.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s")

    embedder_cfg = load_embedder_config(args.config)
    embedder = CLIPEmbedder(config_path=args.config)

    if args.explain:
        run_explain(embedder.model_name, video_ids=[args.video_id], top_k=args.top_k)
        return

    embeddings_dir = Path(embedder_cfg["output_dir"])
    embeddings, records = load_local_embeddings(embeddings_dir, args.video_id)

    overlaps: list[float] = []
    print(f"Comparing pgvector vs numpy for video '{args.video_id}' (top_k={args.top_k})\n")
    for query in DEFAULT_QUERIES:
        text_vec = embedder.embed_text(query)
        if text_vec.ndim == 2:
            text_vec = text_vec[0]

        numpy_tracks = numpy_top_tracks(embeddings, records, args.video_id, text_vec, top_k=args.top_k)
        pg_tracks = pgvector_top_tracks(text_vec, embedder.model_name, [args.video_id], top_k=args.top_k)

        overlap = overlap_at_k(numpy_tracks, pg_tracks)
        overlaps.append(overlap)
        print(f"query={query!r}")
        print(f"  numpy top-{args.top_k} tracker_ids: {[t for _v, t in numpy_tracks]}")
        print(f"  pgvector top-{args.top_k} tracker_ids: {[t for _v, t in pg_tracks]}")
        print(f"  overlap@{args.top_k} = {overlap:.2f}\n")

    mean_overlap = sum(overlaps) / len(overlaps) if overlaps else 0.0
    print(f"Mean overlap@{args.top_k} over {len(overlaps)} queries: {mean_overlap:.3f}")


if __name__ == "__main__":
    main()
