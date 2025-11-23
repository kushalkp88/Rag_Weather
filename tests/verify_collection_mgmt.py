import sys
import os
import time

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))

from src.langgraph_pipeline import SimpleGraph

def test_management():
    graph = SimpleGraph()
    
    print("0. Cleaning up existing collection to ensure fresh state (and index)...")
    graph.qdrant.delete_collection()
    time.sleep(1)
    
    print("1. Initial file list:")
    print(graph.qdrant.list_files())
    
    # Ingest a dummy PDF (we'll just mock the ingestion by calling upsert directly to avoid needing a real PDF)
    # Actually, let's use the pipeline's ingest if possible, but we need a file.
    # Easier to just use the qdrant helper to insert a dummy point with metadata.
    
    print("\n2. Inserting dummy file 'test_doc.pdf'...")
    import uuid
    graph.qdrant.upsert_documents([
        {
            "id": str(uuid.uuid4()),
            "vector": [0.1] * 1536,
            "payload": {"text": "foo", "metadata": {"filename": "test_doc.pdf"}}
        }
    ])
    
    # Allow async indexing to catch up if needed (Qdrant is usually fast)
    time.sleep(1)
    
    print("\n3. File list after insertion:")
    files = graph.qdrant.list_files()
    print(files)
    assert "test_doc.pdf" in files
    
    print("\n4. Deleting 'test_doc.pdf'...")
    graph.qdrant.delete_file("test_doc.pdf")
    time.sleep(1)
    
    print("\n5. File list after deletion:")
    files = graph.qdrant.list_files()
    print(files)
    assert "test_doc.pdf" not in files
    
    print("\n6. Inserting 'doc_to_nuke.pdf'...")
    graph.qdrant.upsert_documents([
        {
            "id": str(uuid.uuid4()),
            "vector": [0.1] * 1536,
            "payload": {"text": "bar", "metadata": {"filename": "doc_to_nuke.pdf"}}
        }
    ])
    time.sleep(1)
    
    print("\n7. Deleting entire collection...")
    graph.qdrant.delete_collection()
    time.sleep(1)
    
    print("\n8. File list after nuking:")
    files = graph.qdrant.list_files()
    print(files)
    assert len(files) == 0

    print("\nSUCCESS: All management tests passed.")

if __name__ == "__main__":
    test_management()
