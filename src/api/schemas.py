from pydantic import BaseModel, Field

class SearchRequest(BaseModel):
    query: str = Field(..., description="Text query describing the object to search for")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of results to return")

class SearchResultItem(BaseModel):
    crop_id: int
    video_id: str
    track_pk: int
    tracker_id: int
    class_name: str
    frame_idx: int
    timestamp_sec: float
    bbox_xyxy: list[float] | dict  # Supports list or dict depending on DB serialization
    frame_w: int | None
    frame_h: int | None
    track_start_sec: float | None
    track_end_sec: float | None
    cosine_distance: float
    similarity_score: float

class SearchResponse(BaseModel):
    query: str
    results: list[SearchResultItem]