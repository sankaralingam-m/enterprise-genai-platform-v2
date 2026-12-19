import httpx

from app.config import OLLAMA_BASE_URL, REQUEST_TIMEOUT
from app.model_provider import ModelProvider


class OllamaClient(ModelProvider):
    """Local Ollama model provider."""

    async def health_check(self):
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                f"{OLLAMA_BASE_URL}/api/tags"
            )
            response.raise_for_status()
            return response.json()

    async def list_models(self):
        data = await self.health_check()
        return data.get("models", [])

    async def generate(self, model: str, prompt: str):
        async with httpx.AsyncClient(
            timeout=REQUEST_TIMEOUT
        ) as client:
            response = await client.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False
                }
            )

            response.raise_for_status()
            return response.json()