# tests/conftest.py
import sys
import os

# Add src to Python path so tests can import neuradynamics
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
from unittest.mock import Mock
from neuradynamics.agents.graph import SimpleGraph
from neuradynamics.rag.retriever import RAGService
from neuradynamics.storage.qdrant import QdrantHelper

@pytest.fixture
def mock_qdrant():
    """Mock Qdrant client for testing"""
    mock = Mock(spec=QdrantHelper)
    mock.search.return_value = []
    mock.list_files.return_value = []
    return mock

@pytest.fixture
def mock_rag_service(mock_qdrant):
    """Mock RAG service with mocked Qdrant"""
    rag = RAGService(qdrant_helper=mock_qdrant)
    return rag

@pytest.fixture
def simple_graph():
    """Create a SimpleGraph instance for testing"""
    return SimpleGraph()

@pytest.fixture
def sample_documents():
    """Sample documents for testing"""
    return [
        {
            "id": "doc1",
            "text": "The capital of France is Paris.",
            "score": 0.95
        },
        {
            "id": "doc2",
            "text": "Paris is known for the Eiffel Tower.",
            "score": 0.85
        }
    ]
