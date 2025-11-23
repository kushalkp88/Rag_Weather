# tests/test_pdf_processing.py
from unittest.mock import patch
from neuradynamics.agents.graph import SimpleGraph

@patch("neuradynamics.rag.chunking.extract_text_from_pdf")
@patch("neuradynamics.core.llm_client.get_embeddings_for_texts")
@patch("neuradynamics.storage.qdrant.QdrantHelper.upsert_documents")
def test_ingest_pdf(mock_upsert, mock_embed, mock_extract):
    mock_extract.return_value = "This is test content. " * 50
    mock_embed.return_value = [[0.0]*1536 for _ in range(3)]
    g = SimpleGraph()
    count = g.ingest_pdf("dummy.pdf")
    assert count > 0
