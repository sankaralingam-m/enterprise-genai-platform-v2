
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.bootstrap import (
    RAGInitializationError,
    build_rag_runtime,
    create_dev_customer_support_resolver,
    is_dev_auth_enabled,
    is_rag_startup_enabled,
)
from app.model_router import ModelRouter
from app.rag_api import router as rag_router
from app.agent_api import router as agent_router
from app.retrieval_api import router as retrieval_router


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    installed_runtime = None
    installed_dev_resolver = False

    if (
        getattr(fastapi_app.state, "retrieval_principal_resolver", None) is None
        and is_dev_auth_enabled()
    ):
        logger.warning(
            "ENABLE_DEV_AUTH is enabled: using DEVELOPMENT-ONLY fixed Customer Support principal."
        )
        fastapi_app.state.retrieval_principal_resolver = (
            create_dev_customer_support_resolver()
        )
        installed_dev_resolver = True

    if (
        getattr(fastapi_app.state, "rag_service", None) is None
        and is_rag_startup_enabled()
    ):
        try:
            installed_runtime = await build_rag_runtime()
        except RAGInitializationError as exc:
            logger.warning(
                "RAG runtime not initialized (%s): %s", exc.code, exc.message
            )
        except Exception:
            logger.warning("RAG runtime initialization failed unexpectedly.")
        else:
            fastapi_app.state.rag_runtime = installed_runtime
            if getattr(fastapi_app.state, "advanced_retrieval_service", None) is None:
                fastapi_app.state.advanced_retrieval_service = (
                    installed_runtime.retrieval_service
                )
            fastapi_app.state.rag_service = installed_runtime.rag_service

    try:
        yield
    finally:
        if installed_runtime is not None:
            installed_runtime.close()
            if getattr(fastapi_app.state, "rag_runtime", None) is installed_runtime:
                fastapi_app.state.rag_runtime = None
            if (
                getattr(fastapi_app.state, "rag_service", None)
                is installed_runtime.rag_service
            ):
                fastapi_app.state.rag_service = None
            if (
                getattr(fastapi_app.state, "advanced_retrieval_service", None)
                is installed_runtime.retrieval_service
            ):
                fastapi_app.state.advanced_retrieval_service = None
        if installed_dev_resolver:
            fastapi_app.state.retrieval_principal_resolver = None


app = FastAPI(
    title="Enterprise GenAI Platform",
    description="Local-first enterprise AI inference API",
    version="0.1.0",
    lifespan=lifespan,
)

router = ModelRouter()
app.state.advanced_retrieval_service = None
app.state.retrieval_principal_resolver = None
app.state.rag_service = None
app.state.rag_runtime = None
app.include_router(retrieval_router)
app.include_router(rag_router)
app.include_router(agent_router)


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
