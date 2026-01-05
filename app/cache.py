import redis
import json
import hashlib
from typing import Optional, List, Any
from app.config import get_settings
import numpy as np

settings = get_settings()

class RedisCache:
    def __init__(self):
        self.client = redis.Redis(
            host=settings.REDIS_HOST,
            port=settings.REDIS_PORT,
            db=settings.REDIS_DB,
            password=settings.REDIS_PASSWORD if settings.REDIS_PASSWORD else None,
            decode_responses=True
        )
    
    def _generate_cache_key(
        self,
        query_vector: List[float],
        top_k: int,
        filters: Optional[List] = None
    ) -> str:
        """Generate deterministic cache key from query parameters"""
        # Round vector to reduce cache key variations
        rounded_vector = [round(x, 4) for x in query_vector]
        
        key_data = {
            "vector": rounded_vector,
            "top_k": top_k,
            "filters": filters or []
        }
        
        key_string = json.dumps(key_data, sort_keys=True)
        hash_key = hashlib.sha256(key_string.encode()).hexdigest()
        return f"search::{hash_key}"
    
    def get_cached_results(
        self,
        query_vector: List[float],
        top_k: int,
        filters: Optional[List] = None
    ) -> Optional[dict]:
        """Retrieve cached search results"""
        if not settings.CACHE_ENABLED:
            return None
        
        try:
            cache_key = self._generate_cache_key(query_vector, top_k, filters)
            cached_data = self.client.get(cache_key)
            
            if cached_data:
                return json.loads(cached_data)
            return None
        except Exception as e:
            print(f"Cache get error: {e}")
            return None
    
    def set_cached_results(
        self,
        query_vector: List[float],
        top_k: int,
        results: dict,
        filters: Optional[List] = None
    ):
        """Store search results in cache"""
        if not settings.CACHE_ENABLED:
            return
        
        try:
            cache_key = self._generate_cache_key(query_vector, top_k, filters)
            self.client.setex(
                cache_key,
                settings.CACHE_TTL,
                json.dumps(results)
            )
        except Exception as e:
            print(f"Cache set error: {e}")
    
    def is_connected(self) -> bool:
        """Check Redis connection"""
        try:
            return self.client.ping()
        except:
            return False
    
    def clear_cache(self):
        """Clear all cached results"""
        try:
            keys = self.client.keys("search::*")
            if keys:
                self.client.delete(*keys)
        except Exception as e:
            print(f"Cache clear error: {e}")

# Global cache instance
cache = RedisCache()