import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))

from src.rag_retriever import RAGService

def test_fallback():
    rag = RAGService()
    # A query unlikely to be in the context
    query = "Who is Rajani Kanth?"
    print(f"Query: {query}")
    response = rag.answer(query)
    print("Response:")
    print(response["answer"])

if __name__ == "__main__":
    test_fallback()
