
from abc import ABC, abstractmethod
from typing import Any


class ModelProvider(ABC):
    """
    Common interface for all AI model providers.

    Every provider must implement generation,
    health checking, and model listing.
    """

    @abstractmethod
    async def generate(
        self,
        model: str,
        prompt: str
    ) -> dict[str, Any]:
        """Generate a response using the selected model."""
        raise NotImplementedError

    @abstractmethod
    async def health_check(self) -> dict[str, Any]:
        """Check whether the provider is available."""
        raise NotImplementedError

    @abstractmethod
    async def list_models(self) -> list[dict[str, Any]]:
        """Return the models available from this provider."""
        raise NotImplementedError
