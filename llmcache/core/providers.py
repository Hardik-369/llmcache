import os
import requests
from .base import BaseLLM

class OpenAIProvider(BaseLLM):
    def __init__(self, api_key: str = None, model: str = "gpt-3.5-turbo"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.url = "https://api.openai.com/v1/chat/completions"

    def generate(self, prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}]
        }
        response = requests.post(self.url, headers=headers, json=data)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

class AnthropicProvider(BaseLLM):
    def __init__(self, api_key: str = None, model: str = "claude-3-haiku-20240307"):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model
        self.url = "https://api.anthropic.com/v1/messages"

    def generate(self, prompt: str) -> str:
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json"
        }
        data = {
            "model": self.model,
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": prompt}]
        }
        response = requests.post(self.url, headers=headers, json=data)
        response.raise_for_status()
        return response.json()["content"][0]["text"]

class MistralProvider(BaseLLM):
    def __init__(self, api_key: str = None, model: str = "mistral-tiny"):
        self.api_key = api_key or os.getenv("MISTRAL_API_KEY")
        self.model = model
        self.url = "https://api.mistral.ai/v1/chat/completions"

    def generate(self, prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}]
        }
        response = requests.post(self.url, headers=headers, json=data)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

class LocalProvider(BaseLLM):
    def generate(self, prompt: str) -> str:
        # Simple mock/local response for testing
        return f"[Local Mock] Response to: {prompt}"

class CustomProvider(BaseLLM):
    """A generic provider for any OpenAI-compatible API (OpenRouter, Groq, etc.)"""
    def __init__(self, api_key: str, base_url: str, model: str):
        self.api_key = api_key
        # Normalize: strip trailing slashes and /chat/completions if present
        self.base_url = base_url.rstrip('/').replace('/chat/completions', '')
        self.model = model

    def generate(self, prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}]
        }
        # Re-append it here to ensure consistency
        response = requests.post(f"{self.base_url}/chat/completions", headers=headers, json=data)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
