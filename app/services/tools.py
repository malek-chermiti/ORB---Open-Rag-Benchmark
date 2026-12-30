from langchain_core.tools import tool
from pinecone import Pinecone
from pinecone.models.documents.score_by import EmbedQuery

from app.config import settings
from app.services.ingest import TEXT_FIELD

DEFAULT_TOP_K = 5


def query_knowledge_base(
    query: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    namespace: str | None = None,
) -> list[dict[str, object]]:
    """Recherche les passages les plus pertinents dans l'index Pinecone."""
    if not settings.pinecone_api_key:
        raise ValueError("PINECONE_API_KEY manquant dans .env")
    if not settings.pinecone_index_name:
        raise ValueError("PINECONE_INDEX_NAME manquant dans .env")

    clean_query = query.strip()
    if not clean_query:
        return []

    target_namespace = namespace or settings.pinecone_namespace
    pc = Pinecone(api_key=settings.pinecone_api_key)
    index = pc.Index(settings.pinecone_index_name)

    response = index.documents.search(
        namespace=target_namespace,
        score_by=[EmbedQuery(query=clean_query, field=TEXT_FIELD)],
        top_k=top_k,
        include_fields=[TEXT_FIELD, "source", "page", "chunk_index"],
    )

    results: list[dict[str, object]] = []
    for doc in response.matches:
        results.append(
            {
                "id": doc.id,
                "score": float(doc.score) if doc.score is not None else 0.0,
                "text": str(doc.get(TEXT_FIELD, "")),
                "source": str(doc.get("source", "")),
                "page": doc.get("page", 1),
                "chunk_index": doc.get("chunk_index", 0),
            }
        )
    return results


@tool("search_knowledge_base")
def search_knowledge_base(query: str) -> str:
    """Search the medical document knowledge base in Pinecone for passages relevant to the user's question."""
    matches = query_knowledge_base(query)
    if not matches:
        return "No relevant passages found in the knowledge base."

    formatted: list[str] = []
    for i, item in enumerate(matches, start=1):
        source = item["source"] or "unknown"
        page = item["page"]
        score = item["score"]
        text = item["text"]
        formatted.append(
            f"[{i}] Source: {source} (page {page}, score {score:.3f})\n{text}"
        )
    return "\n\n".join(formatted)
