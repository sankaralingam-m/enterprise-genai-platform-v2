
from app.config import DEFAULT_MODEL
from app.ollama_client import OllamaClient
from app.model_provider import ModelProvider


class ModelRouter:
    """
    Routes model requests through a provider-independent interface.
    """

    def __init__(self, provider: ModelProvider | None = None):
        self.provider = provider or OllamaClient()

    async def generate(
        self,
        prompt: str,
        model: str | None = None
    ):
        selected_model = model or DEFAULT_MODEL

        available_models = await self.provider.list_models()

        available_names = {
            item["name"] for item in available_models
            if "name" in item
        }

        if selected_model not in available_names:
            raise ValueError(
                f"Model '{selected_model}' is not available."
            )

        return await self.provider.generate(
            model=selected_model,
            prompt=prompt
        )

    async def health_check(self):
        return await self.provider.health_check()

    async def list_models(self):
        return await self.provider.list_models()
