from typing import Dict, Any, Optional
from .providers import OpenAIProvider, AnthropicProvider, MistralProvider, LocalProvider
from .embeddings import get_embedding_model
from .cache import SemanticCache
from ..database.persistence import PersistenceLayer

class CachedLLM:
    def __init__(self, 
                 provider: str = "openai", 
                 model_name: Optional[str] = None,
                 api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 embedding_provider: str = "local",
                 threshold: float = 0.9,
                 ttl: int = 3600,
                 namespace: str = "default",
                 db_path: str = "llmcache.db"):
        
        # Initialize Provider
        if provider == "openai":
            self.provider = OpenAIProvider(api_key=api_key, model=model_name or "gpt-3.5-turbo")
        elif provider == "anthropic":
            self.provider = AnthropicProvider(api_key=api_key, model=model_name or "claude-3-haiku-20240307")
        elif provider == "mistral":
            self.provider = MistralProvider(api_key=api_key, model=model_name or "mistral-tiny")
        elif provider == "custom":
            if not api_key or not base_url or not model_name:
                raise ValueError("Custom provider requires api_key, base_url, and model_name")
            from .providers import CustomProvider
            self.provider = CustomProvider(api_key=api_key, base_url=base_url, model=model_name)
        else:
            self.provider = LocalProvider()

        # Initialize Embedding
        self.embedding_model = get_embedding_model(embedding_provider)
        
        # Initialize Cache
        self.persistence = PersistenceLayer(db_path)
        self.cache = SemanticCache(threshold=threshold, persistence_layer=self.persistence)
        
        self.ttl = ttl
        self.namespace = namespace

    def _normalize_prompt(self, prompt: str) -> str:
        return prompt.strip().lower()

    def query(self, prompt: str, use_cache: bool = True) -> Dict[str, Any]:
        normalized_prompt = self._normalize_prompt(prompt)
        embedding = self.embedding_model.embed(normalized_prompt)

        if use_cache:
            hit = self.cache.get(normalized_prompt, embedding, namespace=self.namespace)
            if hit:
                return {
                    "source": "cache",
                    "response": hit["response"],
                    "timestamp": hit["timestamp"]
                }

        # Cache miss or use_cache=False
        try:
            response = self.provider.generate(prompt)
            self.cache.set(normalized_prompt, embedding, response, 
                           namespace=self.namespace, ttl=self.ttl)
            return {
                "source": "api",
                "response": response,
                "timestamp": None
            }
        except Exception as e:
            # Negative caching (optional, store as "not found" or error)
            self.cache.set(normalized_prompt, embedding, str(e), 
                           namespace=self.namespace, not_found=True, ttl=60)
            raise e

    def get_stats(self) -> Dict[str, Any]:
        return self.cache.stats

    def clear_cache(self):
        self.cache.clear()
