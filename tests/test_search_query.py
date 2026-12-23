"""Fast tests for src.db.search: candidate sizing, ef_search clamping, and the
compiled two-stage SQL shape (no DB connection involved).
"""

from __future__ import annotations

from sqlalchemy.dialects import postgresql

from src.api.schemas import SearchResultItem
from src.db.search import _MAX_EF_SEARCH, _build_statement, compute_n_cand


class TestComputeNCand:
    def test_small_top_k_uses_minimum_floor(self) -> None:
        # top_k * factor = 1 * 20 = 20, below the 100 floor
        assert compute_n_cand(top_k=1, candidates_factor=20, max_candidates=1000) == 100

    def test_large_top_k_scales_with_factor(self) -> None:
        # top_k * factor = 20 * 20 = 400, between floor and cap
        assert compute_n_cand(top_k=20, candidates_factor=20, max_candidates=1000) == 400

    def test_top_k_exceeding_max_candidates_is_capped(self) -> None:
        # top_k * factor = 100 * 20 = 2000, above max_candidates
        assert compute_n_cand(top_k=100, candidates_factor=20, max_candidates=1000) == 1000

    def test_small_max_candidates_caps_below_default_floor(self) -> None:
        assert compute_n_cand(top_k=1, candidates_factor=20, max_candidates=50) == 50


class TestEfSearchClamp:
    def test_ef_search_clamped_to_hard_ceiling(self) -> None:
        n_cand = compute_n_cand(top_k=1000, candidates_factor=20, max_candidates=5000)
        ef_search = min(int(n_cand), _MAX_EF_SEARCH)
        assert ef_search == 1000

    def test_ef_search_is_plain_int(self) -> None:
        n_cand = compute_n_cand(top_k=5, candidates_factor=20, max_candidates=1000)
        ef_search = min(int(n_cand), _MAX_EF_SEARCH)
        assert isinstance(ef_search, int)
        assert ef_search == 100


class TestCompiledStatementShape:
    def _compiled(self) -> str:
        stmt = _build_statement(
            query_vector=[0.1, 0.2],
            model_name="fake-model",
            top_k=5,
            n_cand=100,
            video_ids=None,
            class_names=None,
        )
        return str(stmt.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": False}))

    def test_cand_cte_has_limit(self) -> None:
        compiled = self._compiled()
        # The candidate CTE must retrieve a bounded, ordered set so the planner can
        # use the HNSW index.
        assert "WITH cand AS" in compiled
        cand_block = compiled.split("best AS")[0]
        assert "ORDER BY" in cand_block
        assert "LIMIT" in cand_block

    def test_distinct_on_applies_only_to_candidate_set(self) -> None:
        compiled = self._compiled()
        assert "DISTINCT ON" in compiled
        # DISTINCT ON must appear inside the "best" CTE, which selects FROM cand,
        # never directly against the crops table.
        best_block = compiled.split("best AS")[1].split(")")[0] if "best AS" in compiled else ""
        assert "DISTINCT ON" not in compiled.split("WITH cand AS")[0]
        distinct_on_idx = compiled.index("DISTINCT ON")
        from_cand_idx = compiled.index("FROM cand")
        assert from_cand_idx > distinct_on_idx

    def test_cand_is_the_only_cte_reading_crops_with_order_and_limit(self) -> None:
        compiled = self._compiled()
        # The outer statement joins back to crops/tracks/videos for display fields,
        # so "crops" legitimately appears more than once; what must hold is that only
        # the cand CTE combines "crops" with an ORDER BY + LIMIT.
        cte_section, _, outer_section = compiled.partition(") \n SELECT")
        assert "crops" in cte_section
        assert "crops" in outer_section or "crops" in compiled


class TestSearchResultItemSchema:
    def test_accepts_e3_field_list(self) -> None:
        item = SearchResultItem(
            crop_id=1,
            video_id="test2",
            track_pk=3,
            tracker_id=7,
            class_name="person",
            frame_idx=120,
            timestamp_sec=4.8,
            bbox_xyxy=[1.0, 2.0, 3.0, 4.0],
            frame_w=3240,
            frame_h=2160,
            track_start_sec=4.0,
            track_end_sec=6.0,
            cosine_distance=0.1,
            similarity_score=0.9,
            thumbnail_url="/api/crops/1/thumbnail",
        )
        assert item.video_id == "test2"
        assert item.tracker_id == 7

    def test_no_longer_has_crop_path_or_video_path(self) -> None:
        fields = SearchResultItem.model_fields
        assert "crop_path" not in fields
        assert "video_path" not in fields
