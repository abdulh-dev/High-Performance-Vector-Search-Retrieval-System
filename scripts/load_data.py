import sys
sys.path.append('.')

import numpy as np
from app.index import faiss_index
from app.database import SessionLocal, VectorDocument, init_db
from app.config import get_settings
import uuid

settings = get_settings()

def generate_sample_data(n_samples: int = 10000):
    """Generate sample vectors and metadata"""
    vectors = np.random.randn(n_samples, settings.VECTOR_DIMENSION).astype('float32')
    
    documents = []
    for i in range(n_samples):
        doc_id = str(uuid.uuid4())
        metadata = {
            "category": ["tech", "health", "finance", "sports"][i % 4],
            "timestamp": f"2024-01-{(i % 30) + 1:02d}",
            "source": f"source_{i % 10}",
            "score": float(np.random.rand())
        }
        documents.append((doc_id, metadata))
    
    return vectors, documents

def load_data():
    """Load data into FAISS and PostgreSQL"""
    print("🚀 Starting data load...")
    
    # Initialize database
    init_db()
    
    # Generate sample data
    print("📊 Generating sample data...")
    vectors, documents = generate_sample_data(10000)
    
    # Add to FAISS
    print("🔍 Adding vectors to FAISS index...")
    ids = [doc[0] for doc in documents]
    faiss_index.add_vectors(vectors, ids)
    
    # Save FAISS index
    print("💾 Saving FAISS index...")
    faiss_index.save_index(settings.INDEX_PATH)
    
    # Add metadata to PostgreSQL
    print("🗄️  Adding metadata to PostgreSQL...")
    db = SessionLocal()
    try:
        for i, (doc_id, metadata) in enumerate(documents):
            doc = VectorDocument(
                id=doc_id,
                faiss_id=i,
                metadata=metadata
            )
            db.add(doc)
        
        db.commit()
        print(f"✅ Successfully loaded {len(documents)} documents")
    
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        db.rollback()
    finally:
        db.close()

if __name__ == "__main__":
    load_data()