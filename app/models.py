from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from enum import Enum

class FilterOperator(str, Enum):
    EQUALS = "eq"
    NOT_EQUALS = "ne"
    GREATER_THAN = "gt"
    LESS_THAN = "lt"
    IN = "in"
    NOT_IN = "not_in"

class FilterCriteria(BaseModel):
    field: str
    operator: FilterOperator
    value: Any

class SearchRequest(BaseModel):
    query_vector: List[float] = Field(..., min_items=1)
    top_k: int = Field(default=10, ge=1, le=100)
    filters: Optional[List[FilterCriteria]] = None
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=10, ge=1, le=100)
    use_cache: bool = True
    
    @validator('query_vector')
    def validate_vector_dimension(cls, v):
        from app.config import get_settings
        settings = get_settings()
        if len(v) != settings.VECTOR_DIMENSION:
            raise ValueError(
                f"Vector dimension must be {settings.VECTOR_DIMENSION}"
            )
        return v

class SearchResult(BaseModel):
    id: str
    score: float
    metadata: Dict[str, Any]

class SearchResponse(BaseModel):
    results: List[SearchResult]
    total: int
    page: int
    page_size: int
    query_time_ms: float
    cache_hit: bool

class Document(BaseModel):
    id: str
    vector: List[float]
    metadata: Dict[str, Any]

class HealthResponse(BaseModel):
    status: str
    version: str
    index_size: int
    cache_connected: bool
    db_connected: bool