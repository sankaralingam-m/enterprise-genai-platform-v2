
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.model_router import ModelRouter
from app.retrieval_api import router as retrieval_router


app = FastAPI(
    title="Enterprise GenAI Platform",
    description="Local-first enterprise AI inference API",
    version="0.1.0"
)

router = ModelRouter()
app.state.advanced_retrieval_service = None
app.state.retrieval_principal_resolver = None
app.include_router(retrieval_router)


class GenerateRequest(BaseModel):
    prompt: str
    model: str | None = None


@app.get("/")
async def root():
    return {
        "message": "Enterprise GenAI API is running"
    }


@app.get("/health")
async def health():
    try:
        await router.health_check()

        return {
            "status": "healthy",
            "provider": "ollama"
        }

    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Ollama service is unavailable."
        )

    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="Ollama health check timed out."
        )

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=502,
            detail="Ollama returned an unexpected HTTP error."
        )


@app.get("/models")
async def models():
    try:
        available_models = await router.list_models()

        return {
            "models": available_models
        }

    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama."
        )

    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="Ollama model listing timed out."
        )

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=502,
            detail="Ollama returned an unexpected HTTP error."
        )


@app.post("/generate")
async def generate(request: GenerateRequest):

    if not request.prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="Prompt cannot be empty"
        )

    try:
        result = await router.generate(
            prompt=request.prompt,
            model=request.model
        )

        return {
            "model": result.get("model"),
            "response": result.get("response"),
            "done": result.get("done")
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to the local Ollama service."
        )

    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="Model generation timed out."
        )

    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama returned an error: {exc.response.status_code}"
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected model generation error occurred."
        )
