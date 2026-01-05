from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    # API Settings
    API_TITLE: str = "Vector Search API"
    API_VERSION: str = "1.0.0"
    
    # FAISS Settings
    VECTOR_DIMENSION: int = 768  # Change based on your embeddings
    INDEX_TYPE: str = "IVF"  # Options: FLAT, IVF, HNSW
    NLIST: int = 100  # Number of clusters for IVF
    NPROBE: int = 10  # Number of clusters to search
    
    # Redis Settings
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_PASSWORD: str = ""
    CACHE_TTL: int = 3600  # 1 hour
    CACHE_ENABLED: bool = True
    
    # PostgreSQL Settings
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "vector_search"
    
    # Performance Settings
    MAX_CONCURRENT_SEARCHES: int = 10
    DEFAULT_TOP_K: int = 10
    MAX_TOP_K: int = 100
    
    # Index Path
    INDEX_PATH: str = "indices/faiss_index.bin"
    
    class Config:
        env_file = ".env"

@lru_cache()
def get_settings():
    return Settings()