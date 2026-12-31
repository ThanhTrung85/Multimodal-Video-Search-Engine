from pydantic import BaseModel, Field, field_validator

class SearchRequest(BaseModel):
    query: str = Field(
        ..., min_length=1, max_length=300, description="Text query describing the object to search for"
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Number of results to return")
    video_ids: list[str] | None = Field(default=None, description="Restrict results to these video IDs")
    class_names: list[str] | None = Field(default=None, description="Restrict results to these class names")

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value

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
    thumbnail_url: str

class SearchResponse(BaseModel):
    query: str
    results: list[SearchResultItem]

class HealthResponse(BaseModel):
    status: str
    embedding_model: str | None
    db_ok: bool
    models_in_db: dict[str, int]

class VideoInfo(BaseModel):
    video_id: str
    name: str
    duration_sec: float | None
    fps: float | None
    width: int | None
    height: int | None