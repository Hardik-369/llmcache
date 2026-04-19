from abc import ABC, abstractmethod
from typing import List

class BaseLLM(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate a response for the given prompt."""
        pass

class BaseEmbedding(ABC):
    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """Generate an embedding vector for the given text."""
        pass
