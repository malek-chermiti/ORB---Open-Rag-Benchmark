import hashlib
import re
from pathlib import Path
from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone
from pypdf import PdfReader

from app.config import settings
   
BATCH_SIZE = 96
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
TEXT_FIELD = "chunk_text"



def _make_doc_prefix(file_path: Path) -> str:
    """Construit un préfixe ASCII unique et lisible pour les identifiants Pinecone."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", file_path.stem).strip("-") or "doc"
    digest = hashlib.sha1(file_path.name.encode("utf-8")).hexdigest()[:8]
    return f"{slug[:40]}-{digest}"


def load_file(file_path: str | Path) -> list[Document]:
    """Charge un fichier PDF, DOCX ou TXT en une liste de documents LangChain."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    suffix = path.suffix.lower()
    docs: list[Document] = []

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": path.name, "page": page_num},
                    )
                )
    elif suffix == ".docx":
        docx_file = DocxDocument(str(path))
        text = "\n".join(p.text for p in docx_file.paragraphs if p.text.strip()).strip()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": path.name, "page": 1},
                )
            )
    elif suffix == ".txt":
        text = path.read_text(encoding="utf-8").strip()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": path.name, "page": 1},
                )
            )
    else:
        raise ValueError(f"Format non supporté : {suffix} (acceptés : .pdf, .docx, .txt)")

    if not docs:
        raise ValueError(f"Aucun texte exploitable extrait de : {path.name}")

    return docs


def split_documents(
    docs: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Découpe les documents avec RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    return [chunk for chunk in chunks if chunk.page_content.strip()]


def build_pinecone_documents(file_path: str | Path, chunks: list[Document]) -> list[dict[str, object]]:
    """Formate les chunks selon le schéma de l'index Pinecone (champ chunk_text)."""
    path = Path(file_path)
    prefix = _make_doc_prefix(path)
    records: list[dict[str, object]] = []

    for idx, chunk in enumerate(chunks):
        records.append(
            {
                "_id": f"{prefix}-chunk-{idx}",
                TEXT_FIELD: chunk.page_content,
                "source": chunk.metadata.get("source", path.name),
                "page": int(chunk.metadata.get("page", 1)),
                "chunk_index": idx,
            }
        )

    return records


def ingest_data(
    file_path: str | Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    batch_size: int = BATCH_SIZE,
    namespace: str | None = None,
) -> dict[str, object]:
    """Charge, découpe et indexe un fichier dans Pinecone par lots de 96."""
    if not settings.pinecone_api_key:
        raise ValueError("PINECONE_API_KEY manquant dans .env")
    if not settings.pinecone_index_name:
        raise ValueError("PINECONE_INDEX_NAME manquant dans .env")

    path = Path(file_path)
    target_namespace = namespace or settings.pinecone_namespace

    docs = load_file(path)
    chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    documents = build_pinecone_documents(path, chunks)

    pc = Pinecone(api_key=settings.pinecone_api_key)
    index = pc.Index(settings.pinecone_index_name)

    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        index.documents.upsert(namespace=target_namespace, documents=batch)

    print("✅ Ingestion Complete!")

    return {
        "file": path.name,
        "pages": len(docs),
        "chunks": len(documents),
        "index": settings.pinecone_index_name,
        "namespace": target_namespace,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("Usage : python -m app.services.ingest <chemin_du_fichier>")

    result = ingest_data(sys.argv[1])
    print(result)
