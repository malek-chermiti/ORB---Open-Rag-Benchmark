from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from app.services import ingest


def test_load_file_txt_and_unsupported(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Protocole médical test.", encoding="utf-8")

    docs = ingest.load_file(txt_file)
    assert len(docs) == 1
    assert docs[0].page_content == "Protocole médical test."
    assert docs[0].metadata == {"source": "notes.txt", "page": 1}

    bad_file = tmp_path / "notes.csv"
    bad_file.write_text("a,b\n1,2", encoding="utf-8")
    with pytest.raises(ValueError, match="Format non supporté"):
        ingest.load_file(bad_file)


def test_split_and_build_pinecone_documents_ascii_ids() -> None:
    docs = [
        Document(
            page_content="Paragraphe médical. " * 120,
            metadata={"source": "Étude médicale (2026).pdf", "page": 3},
        )
    ]
    chunks = ingest.split_documents(docs, chunk_size=1000, chunk_overlap=200)
    assert len(chunks) >= 2

    records = ingest.build_pinecone_documents("Étude médicale (2026).pdf", chunks)
    assert len(records) == len(chunks)
    for idx, rec in enumerate(records):
        assert isinstance(rec["_id"], str)
        assert rec["_id"].isascii()
        assert rec["chunk_text"] == chunks[idx].page_content
        assert rec["source"] == "Étude médicale (2026).pdf"
        assert rec["page"] == 3
        assert rec["chunk_index"] == idx


def test_ingest_data_batches_by_96(tmp_path: Path) -> None:
    txt_file = tmp_path / "grand_doc.txt"
    txt_file.write_text("Contenu", encoding="utf-8")

    fake_chunks = [
        Document(page_content=f"Chunk {i}", metadata={"source": "grand_doc.txt", "page": 1})
        for i in range(100)
    ]

    mock_pc = MagicMock()
    mock_index = mock_pc.return_value.Index.return_value

    with (
        patch.object(ingest, "split_documents", return_value=fake_chunks),
        patch.object(ingest, "Pinecone", mock_pc),
    ):
        result = ingest.ingest_data(txt_file, namespace="test-ns")

    assert result["chunks"] == 100
    assert result["namespace"] == "test-ns"
    assert mock_index.documents.upsert.call_count == 2
    first_batch = mock_index.documents.upsert.call_args_list[0].kwargs["documents"]
    second_batch = mock_index.documents.upsert.call_args_list[1].kwargs["documents"]
    assert len(first_batch) == 96
    assert len(second_batch) == 4
