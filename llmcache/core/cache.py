import numpy as np
import json
import time
import hashlib
from typing import List, Dict, Any, Optional
from ..database.persistence import PersistenceLayer

class SemanticCache:
    def __init__(self, 
                 threshold: float = 0.9, 
                 num_buckets: int = 1024, 
                 embedding_dim: int = 384, # Default for MiniLM
                 lsh_bits: int = 10,
                 persistence_layer: Optional[PersistenceLayer] = None):
        self.threshold = threshold
        self.num_buckets = num_buckets
        self.lsh_bits = lsh_bits
        self.persistence = persistence_layer
        
        # Buckets: Dict[bucket_id, List[Entry]]
        self.buckets: Dict[int, List[Dict[str, Any]]] = {}
        self.stats = {
            "positive_hits": 0,
            "negative_hits": 0,
            "misses": 0,
            "max_depth": 0
        }
        
        # Generate random vectors for LSH (fixed for consistency across restarts)
        # Using a seed ensures we get the same projections
        np.random.seed(42)
        self.random_proj = np.random.randn(lsh_bits, embedding_dim)

        if self.persistence:
            self._load_from_db()

    def _get_bucket_id(self, embedding: List[float]) -> int:
        v = np.array(embedding)
        # Random projection LSH
        projections = np.dot(self.random_proj, v)
        bits = (projections > 0).astype(int)
        # Convert bits to integer bucket ID
        bucket_id = 0
        for bit in bits:
            bucket_id = (bucket_id << 1) | bit
        return bucket_id

    def _cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        v1 = np.array(v1)
        v2 = np.array(v2)
        return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

    def _load_from_db(self):
        entries = self.persistence.load_all_entries()
        for query, embedding_json, response, namespace, timestamp, not_found, ttl in entries:
            embedding = json.loads(embedding_json)
            # Check if expired
            if ttl > 0 and (time.time() - timestamp) > ttl:
                continue
                
            entry = {
                "query": query,
                "embedding": embedding,
                "response": response,
                "namespace": namespace,
                "timestamp": timestamp,
                "not_found": bool(not_found),
                "ttl": ttl
            }
            bucket_id = self._get_bucket_id(embedding)
            if bucket_id not in self.buckets:
                self.buckets[bucket_id] = []
            self.buckets[bucket_id].append(entry)

    def get(self, query: str, embedding: List[float], namespace: str = "default") -> Optional[Dict[str, Any]]:
        bucket_id = self._get_bucket_id(embedding)
        bucket = self.buckets.get(bucket_id, [])
        
        best_match = None
        best_sim = -1.0
        
        depth = len(bucket)
        if depth > self.stats["max_depth"]:
            self.stats["max_depth"] = depth

        for entry in bucket:
            if entry["namespace"] != namespace:
                continue
                
            # Check TTL
            if entry["ttl"] > 0 and (time.time() - entry["timestamp"]) > entry["ttl"]:
                continue

            sim = self._cosine_similarity(embedding, entry["embedding"])
            if sim > self.threshold and sim > best_sim:
                best_match = entry
                best_sim = sim

        if best_match:
            if best_match["not_found"]:
                self.stats["negative_hits"] += 1
            else:
                self.stats["positive_hits"] += 1
            return best_match
        
        self.stats["misses"] += 1
        return None

    def set(self, query: str, embedding: List[float], response: str, 
            namespace: str = "default", not_found: bool = False, ttl: int = 3600):
        bucket_id = self._get_bucket_id(embedding)
        entry = {
            "query": query,
            "embedding": embedding,
            "response": response,
            "namespace": namespace,
            "timestamp": time.time(),
            "not_found": not_found,
            "ttl": ttl
        }
        
        if bucket_id not in self.buckets:
            self.buckets[bucket_id] = []
            
        # LRU eviction within bucket (keep max 100 entries per bucket)
        if len(self.buckets[bucket_id]) >= 100:
            self.buckets[bucket_id].pop(0)
            
        self.buckets[bucket_id].append(entry)
        
        if self.persistence:
            self.persistence.save_entry(query, embedding, response, namespace, int(not_found), ttl)

    def clear(self):
        self.buckets = {}
        if self.persistence:
            self.persistence.clear()
        self.stats = {"positive_hits": 0, "negative_hits": 0, "misses": 0, "max_depth": 0}
