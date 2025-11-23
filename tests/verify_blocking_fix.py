import sys
import os
import time
import uuid

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))

from src.langgraph_pipeline import SimpleGraph

def test_blocking_fix():
    graph = SimpleGraph()
    
    # Clean slate
    print("0. Cleaning up...")
    graph.qdrant.delete_collection()
    time.sleep(1)
    
    # 1. Ingest + Query simultaneously
    print("\n1. Testing Ingest + Query...")
    # We can't easily mock the file upload here without a real file path, 
    # but we can mock the ingest_pdf call or just create a dummy file.
    
    dummy_pdf_path = "dummy_test.pdf"
    with open(dummy_pdf_path, "wb") as f:
        f.write(b"%PDF-1.4\n%...") # Minimal dummy PDF header
    
    # Mock chunk_pdf_text to return something valid without needing a real PDF parser
    # We'll just monkeypatch it for this test
    import src.langgraph_pipeline
    
    original_chunk = src.langgraph_pipeline.chunk_pdf_text
    def mock_chunk(path):
        return [{"id": str(uuid.uuid4()), "text": "This is a test document about Foobar.", "metadata": {}}]
    
    src.langgraph_pipeline.chunk_pdf_text = mock_chunk
    
    try:
        # First run: Ingest + Query
        resp = graph.handle_input("What is this about?", pdf_path=dummy_pdf_path, filename="dummy_test.pdf")
        print("Response 1:", resp)
        
        assert resp["type"] == "pdf"
        assert "ingested successfully" in resp["payload"]["answer"]
        assert "Foobar" in resp["payload"]["answer"] or "Foobar" in str(resp["payload"]["sources"])
        
        # Second run: Same file + Query (Should skip ingestion)
        print("\n2. Testing Duplicate Skip + Query...")
        resp = graph.handle_input("What is this about?", pdf_path=dummy_pdf_path, filename="dummy_test.pdf")
        print("Response 2:", resp)
        
        assert resp["type"] == "pdf"
        assert "already exists" in resp["payload"]["answer"]
        
        print("\nSUCCESS: Blocking fix verified.")
        
    finally:
        # Restore original function and cleanup
        src.langgraph_pipeline.chunk_pdf_text = original_chunk
        if os.path.exists(dummy_pdf_path):
            os.remove(dummy_pdf_path)

if __name__ == "__main__":
    test_blocking_fix()
