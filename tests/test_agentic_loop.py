# tests/test_agentic_loop.py
import pytest
from unittest.mock import patch, Mock
from neuradynamics.agents.graph import SimpleGraph

@patch("neuradynamics.rag.retriever.RAGService.retrieve")
@patch("neuradynamics.rag.retriever.RAGService.grade_documents")
@patch("neuradynamics.rag.retriever.RAGService.rewrite_query")
@patch("neuradynamics.core.llm_client.simple_prompt_answer")
def test_agentic_loop_with_retry(mock_prompt, mock_rewrite, mock_grade, mock_retrieve):
    """Test that the agentic loop retries with query rewriting when docs are irrelevant"""
    
    # Setup: First retrieval returns irrelevant docs, second returns relevant
    mock_retrieve.side_effect = [
        [{"id": "1", "text": "Irrelevant content", "score": 0.3}],  # First attempt
        [{"id": "2", "text": "Relevant content about Paris", "score": 0.9}]  # After rewrite
    ]
    
    # First grading returns empty (irrelevant), second returns docs (relevant)
    mock_grade.side_effect = [
        [],  # First attempt: no relevant docs
        [{"id": "2", "text": "Relevant content about Paris", "score": 0.9}]  # After rewrite
    ]
    
    mock_rewrite.return_value = "What is the capital city of France?"
    mock_prompt.return_value = "The capital of France is Paris."
    
    graph = SimpleGraph()
    result = graph.rag_query("capital france")
    
    # Assertions
    assert mock_retrieve.call_count == 2, "Should retry retrieval"
    assert mock_grade.call_count == 2, "Should grade twice"
    assert mock_rewrite.call_count == 1, "Should rewrite query once"
    assert "Paris" in result["answer"]


@patch("neuradynamics.rag.retriever.RAGService.retrieve")
@patch("neuradynamics.rag.retriever.RAGService.grade_documents")
@patch("neuradynamics.core.llm_client.simple_prompt_answer")
def test_agentic_loop_success_first_try(mock_prompt, mock_grade, mock_retrieve):
    """Test that the loop succeeds on first try with relevant docs"""
    
    mock_retrieve.return_value = [
        {"id": "1", "text": "Paris is the capital of France", "score": 0.95}
    ]
    mock_grade.return_value = [
        {"id": "1", "text": "Paris is the capital of France", "score": 0.95}
    ]
    mock_prompt.return_value = "The capital of France is Paris."
    
    graph = SimpleGraph()
    result = graph.rag_query("What is the capital of France?")
    
    # Should succeed immediately
    assert mock_retrieve.call_count == 1
    assert mock_grade.call_count == 1
    assert "Paris" in result["answer"]


@patch("neuradynamics.rag.retriever.RAGService.retrieve")
@patch("neuradynamics.rag.retriever.RAGService.grade_documents")
@patch("neuradynamics.rag.retriever.RAGService.rewrite_query")
@patch("neuradynamics.rag.retriever.RAGService.answer")
def test_agentic_loop_max_retries(mock_answer, mock_rewrite, mock_grade, mock_retrieve):
    """Test that the loop falls back after max retries"""
    
    # All attempts return irrelevant docs
    mock_retrieve.return_value = [{"id": "1", "text": "Irrelevant", "score": 0.2}]
    mock_grade.return_value = []  # Always irrelevant
    mock_rewrite.return_value = "rewritten query"
    mock_answer.return_value = {"answer": "Fallback answer", "sources": []}
    
    graph = SimpleGraph()
    result = graph.rag_query("obscure question")
    
    # Should retry 3 times then fallback
    assert mock_retrieve.call_count == 3
    assert mock_grade.call_count == 3
    assert mock_rewrite.call_count == 3
    assert mock_answer.call_count == 1, "Should fallback to rag.answer()"
