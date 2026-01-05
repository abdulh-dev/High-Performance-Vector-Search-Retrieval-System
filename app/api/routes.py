from fastapi import APIRouter, HTTPException, Depends, Query
from typing import List
import time
import numpy as np
from sqlalchemy.orm import Session

from app.models import (
    SearchRequest, SearchResponse, SearchResult,
    HealthResponse, Document
)
from app.index import faiss_index
from app.cache import cache
from app.database import get_db, VectorDocument
from app.config import get_settings

router = APIRouter()
settings = get_settings()

@router.post("/search", response_model=SearchResponse)
async def search_vectors(request: SearchRequest, db: Session = Depends(get_db)):
    """
    Search for similar vectors
    
    - **query_vector**: The query vector (must match VECTOR_DIMENSION)
    - **top_k**: Number of results to return
    - **filters**: Optional metadata filters
    - **use_cache**: Whether to use Redis cache
    """
    start_time = time.time()
    cache_hit = False
    
    # Check cache first
    if request.use_cache:
        cached_results = cache.get_cached_results(
            request.query_vector,
            request.top_k,
            request.filters
        )
        
        if cached_results:
            cache_hit = True
            query_time = (time.time() - start_time) * 1000
            cached_results['query_time_ms'] = query_time
            cached_results['cache_hit'] = cache_hit
            return SearchResponse(**cached_results)
    
    # Perform FAISS search
    query_array = np.array(request.query_vector, dtype=np.float32)
    
    # Fetch more results if filtering
    fetch_k = request.top_k
    if request.filters:
        fetch_k = request.top_k * 3  # Oversample for filtering
    
    distances, indices = faiss_index.search(query_array, k=fetch_k)
    
    # Get document metadata
    results = []
    for i, (distance, faiss_id) in enumerate(zip(distances, indices)):
        if faiss_id == -1:  # No more results
            break
        
        doc_id = faiss_index.get_document_id(int(faiss_id))
        if not doc_id:
            continue
        
        # Fetch metadata from database
        doc = db.query(VectorDocument).filter(
            VectorDocument.id == doc_id
        ).first()
        
        if not doc:
            continue
        
        # Apply filters
        if request.filters and not apply_filters(doc.metadata, request.filters):
            continue
        
        results.append(SearchResult(
            id=doc.id,
            score=float(distance),
            metadata=doc.metadata
        ))
        
        # Stop when we have enough results
        if len(results) >= request.top_k:
            break
    
    # Apply pagination
    start_idx = (request.page - 1) * request.page_size
    end_idx = start_idx + request.page_size
    paginated_results = results[start_idx:end_idx]
    
    query_time = (time.time() - start_time) * 1000
    
    response_data = {
        "results": paginated_results,
        "total": len(results),
        "page": request.page,
        "page_size": request.page_size,
        "query_time_ms": query_time,
        "cache_hit": cache_hit
    }
    
    # Cache results
    if request.use_cache:
        cache.set_cached_results(
            request.query_vector,
            request.top_k,
            response_data,
            request.filters
        )
    
    return SearchResponse(**response_data)

def apply_filters(metadata: dict, filters: List) -> bool:
    """Apply metadata filters"""
    for filter_criteria in filters:
        field = filter_criteria.field
        operator = filter_criteria.operator
        value = filter_criteria.value
        
        if field not in metadata:
            return False
        
        field_value = metadata[field]
        
        if operator == "eq" and field_value != value:
            return False
        elif operator == "ne" and field_value == value:
            return False
        elif operator == "gt" and field_value <= value:
            return False
        elif operator == "lt" and field_value >= value:
            return False
        elif operator == "in" and field_value not in value:
            return False
        elif operator == "not_in" and field_value in value:
            return False
    
    return True

@router.get("/search/{document_id}", response_model=Document)
async def get_document(document_id: str, db: Session = Depends(get_db)):
    """Get document by ID"""
    doc = db.query(VectorDocument).filter(
        VectorDocument.id == document_id
    ).first()
    
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Note: We don't return the actual vector here for efficiency
    # Add it if needed
    return Document(
        id=doc.id,
        vector=[],  # Empty for efficiency
        metadata=doc.metadata
    )

@router.get("/health", response_model=HealthResponse)
async def health_check(db: Session = Depends(get_db)):
    """Health check endpoint"""
    try:
        # Check database
        db.execute("SELECT 1")
        db_connected = True
    except:
        db_connected = False
    
    return HealthResponse(
        status="healthy" if db_connected and cache.is_connected() else "degraded",
        version=settings.API_VERSION,
        index_size=faiss_index.size,
        cache_connected=cache.is_connected(),
        db_connected=db_connected
    )

@router.post("/cache/clear")
async def clear_cache():
    """Clear Redis cache"""
    cache.clear_cache()
    return {"message": "Cache cleared"}