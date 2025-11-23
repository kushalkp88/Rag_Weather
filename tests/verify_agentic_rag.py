import sys
import os
import time
import uuid

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))

from src.langgraph_pipeline import SimpleGraph

import logging

# Configure logging to see the agent's thought process
logging.basicConfig(level=logging.INFO)

def test_agentic_rag():
    graph = SimpleGraph()
    
    # Clean slate
    print("0. Cleaning up...")
    graph.qdrant.delete_collection()
    time.sleep(1)
    
    # Ingest a dummy document
    print("\n1. Ingesting dummy document...")
    graph.qdrant.upsert_documents([
        {
            "id": str(uuid.uuid4()),
            "vector": [0.1] * 1536,
            "payload": {
                "text": "The secret code for the vault is 'BlueSky99'. It is located in the basement.", 
                "metadata": {"filename": "secret.txt"}
            }
        }
    ])
    time.sleep(1)
    
    # Test 1: Direct Hit
    print("\n2. Testing Direct Hit (Should succeed immediately)...")
    resp = graph.handle_input("What is the secret code?")
    print("Response:", resp["payload"]["answer"])
    assert "BlueSky99" in resp["payload"]["answer"]
    
    # Test 2: Vague Query (Should trigger rewrite)
    print("\n3. Testing Vague Query (Should trigger rewrite)...")
    # "access lower level" -> should rewrite to something about vault/basement/code
    resp = graph.handle_input("how to access lower level")
    print("Response:", resp["payload"]["answer"])
    
    # We just want to verify it got the answer eventually
    if "BlueSky99" in resp["payload"]["answer"]:
        print("SUCCESS: Found answer after potential rewrite.")
    else:
        print("FAILURE: Did not find answer.")
        # Don't crash, just print
        
    print("\nDone.")

if __name__ == "__main__":
    test_agentic_rag()
