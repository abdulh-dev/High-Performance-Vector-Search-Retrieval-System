import faiss
import numpy as np
from typing import List, Tuple, Optional
import pickle
import os
from app.config import get_settings
from app.database import SessionLocal, VectorDocument
from sqlalchemy import and_

settings = get_settings()

class FAISSIndexManager:
    def __init__(self):
        self.index = None
        self.id_map = {}  # Maps FAISS ID to document ID
        self.load_or_create_index()
    
    def load_or_create_index(self):
        """Load existing index or create new one"""
        if os.path.exists(settings.INDEX_PATH):
            self.load_index(settings.INDEX_PATH)
        else:
            self.create_index()
    
    def create_index(self):
        """Create new FAISS index based on configuration"""
        d = settings.VECTOR_DIMENSION
        
        if settings.INDEX_TYPE == "FLAT":
            # Exact search - best for < 1M vectors
            self.index = faiss.IndexFlatL2(d)
        
        elif settings.INDEX_TYPE == "IVF":
            # IVF index - good for 1M-10M vectors
            quantizer = faiss.IndexFlatL2(d)
            self.index = faiss.IndexIVFFlat(
                quantizer,
                d,
                settings.NLIST,  # number of clusters
                faiss.METRIC_L2
            )
        
        elif settings.INDEX_TYPE == "HNSW":
            # HNSW index - best for 10M+ vectors
            self.index = faiss.IndexHNSWFlat(d, 32)
            self.index.hnsw.efConstruction = 200
            self.index.hnsw.efSearch = 50
        
        else:
            raise ValueError(f"Unknown index type: {settings.INDEX_TYPE}")
    
    def train_index(self, vectors: np.ndarray):
        """Train index if required (IVF needs training)"""
        if settings.INDEX_TYPE == "IVF":
            print(f"Training IVF index with {len(vectors)} vectors...")
            if not self.index.is_trained:
                self.index.train(vectors)
            print("Training complete")
    
    def add_vectors(self, vectors: np.ndarray, ids: List[str]):
        """Add vectors to index"""
        if settings.INDEX_TYPE == "IVF" and not self.index.is_trained:
            self.train_index(vectors)
        
        # Normalize vectors (optional but recommended for cosine similarity)
        vectors = self._normalize_vectors(vectors)
        
        # Add to FAISS
        start_id = self.index.ntotal
        self.index.add(vectors)
        
        # Update ID mapping
        for i, doc_id in enumerate(ids):
            faiss_id = start_id + i
            self.id_map[faiss_id] = doc_id
    
    def search(
        self,
        query_vector: np.ndarray,
        k: int = 10,
        nprobe: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Search for nearest neighbors"""
        # Normalize query vector
        query_vector = self._normalize_vectors(query_vector.reshape(1, -1))
        
        # Set nprobe for IVF index
        if settings.INDEX_TYPE == "IVF":
            self.index.nprobe = nprobe or settings.NPROBE
        
        # Search
        distances, indices = self.index.search(query_vector, k)
        
        return distances[0], indices[0]
    
    def _normalize_vectors(self, vectors: np.ndarray) -> np.ndarray:
        """Normalize vectors to unit length"""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # Avoid division by zero
        norms[norms == 0] = 1
        return vectors / norms
    
    def save_index(self, path: str):
        """Save index and ID map to disk"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        faiss.write_index(self.index, path)
        
        # Save ID map
        map_path = path.replace('.bin', '_map.pkl')
        with open(map_path, 'wb') as f:
            pickle.dump(self.id_map, f)
        
        print(f"Index saved to {path}")
    
    def load_index(self, path: str):
        """Load index and ID map from disk"""
        self.index = faiss.read_index(path)
        
        # Load ID map
        map_path = path.replace('.bin', '_map.pkl')
        if os.path.exists(map_path):
            with open(map_path, 'rb') as f:
                self.id_map = pickle.load(f)
        
        print(f"Index loaded from {path} ({self.index.ntotal} vectors)")
    
    def get_document_id(self, faiss_id: int) -> Optional[str]:
        """Convert FAISS ID to document ID"""
        return self.id_map.get(faiss_id)
    
    @property
    def size(self) -> int:
        """Get number of vectors in index"""
        return self.index.ntotal if self.index else 0

# Global index instance
faiss_index = FAISSIndexManager()