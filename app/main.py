from fastapi import FastAPI

from app.config import settings

app = FastAPI(
    title="ORB - Open Rag Benchmark",
    description="API de benchmark RAG multi-stratégies avec Pinecone et Ollama.",
    version="0.1.0",
)


@app.get("/health", tags=["system"])
def health_check() -> dict[str, str]:
    """Vérifie que l'API fonctionne."""
    return {
        "status": "ok",
        "model": settings.ollama_model,
        "index": settings.pinecone_index_name,
    }
