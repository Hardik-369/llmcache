import sqlite3
import json
import time
from typing import List, Optional, Tuple

class PersistenceLayer:
    def __init__(self, db_path: str = "llmcache.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT,
                    embedding BLOB,
                    response TEXT,
                    namespace TEXT,
                    timestamp REAL,
                    not_found INTEGER,
                    ttl INTEGER
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_namespace ON cache_entries(namespace)")

    def save_entry(self, query: str, embedding: List[float], response: str, 
                   namespace: str, not_found: int, ttl: int):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO cache_entries (query, embedding, response, namespace, timestamp, not_found, ttl)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (query, json.dumps(embedding), response, namespace, time.time(), not_found, ttl))

    def load_all_entries(self) -> List[Tuple]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT query, embedding, response, namespace, timestamp, not_found, ttl FROM cache_entries")
            return cursor.fetchall()

    def delete_by_query(self, query: str, namespace: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM cache_entries WHERE query = ? AND namespace = ?", (query, namespace))

    def clear(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM cache_entries")
