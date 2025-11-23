# tests/test_rag_retrieval.py
from unittest.mock import patch
from neuradynamics.rag.retriever import RAGService
from neuradynamics.storage.qdrant import QdrantHelper

@patch.object(QdrantHelper, "search")
@patch("neuradynamics.core.llm_client.simple_prompt_answer")
def test_rag_answer(mock_prompt, mock_search):
    mock_search.return_value = [
        {"id": "1", "score": 0.9, "payload": {"text": "Paragraph about X"}}
    ]
    mock_prompt.return_value = "Answer about X"
    rag = RAGService()
    res = rag.answer("What is X?")
    assert "answer" in res
    assert isinstance(res["sources"], list)
