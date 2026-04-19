import os
import requests
from typing import List
from .base import BaseEmbedding

class MistralEmbedding(BaseEmbedding):
    def __init__(self, api_key: str = None, model: str = "mistral-embed"):
        self.api_key = api_key or os.getenv("MISTRAL_API_KEY")
        self.model = model
        self.url = "https://api.mistral.ai/v1/embeddings"

    def embed(self, text: str) -> List[float]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": self.model,
            "input": [text]
        }
        response = requests.post(self.url, headers=headers, json=data)
        response.raise_for_status()
        return response.json()["data"][0]["embedding"]

class LocalEmbedding(BaseEmbedding):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed(self, text: str) -> List[float]:
        embedding = self.model.encode(text)
        return embedding.tolist()

def get_embedding_model(provider: str = "local") -> BaseEmbedding:
    if provider == "mistral":
        return MistralEmbedding()
    return LocalEmbedding()
