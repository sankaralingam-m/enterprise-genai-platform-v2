
import os

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

DEFAULT_MODEL = os.getenv(
    "DEFAULT_MODEL",
    "llama3.2:latest"
)

REQUEST_TIMEOUT = 180.0
