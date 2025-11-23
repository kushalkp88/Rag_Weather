# streamlit_app.py
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import streamlit as st
from neuradynamics.agents.graph import SimpleGraph
import tempfile
import os
import logging
import time

st.set_page_config(page_title="RAG + Weather Demo", layout="centered")
logger = logging.getLogger(__name__)

@st.cache_resource
def get_graph():
    return SimpleGraph()

def main():
    st.title("Weather + PDF RAG")
    st.markdown("Ask `weather in <city>` for live weather, or upload a PDF and ask questions about it.")

    graph = get_graph()

    # Sidebar for Knowledge Base Management
    with st.sidebar:
        st.header("Knowledge Base Management")
        
        # List files
        files = graph.qdrant.list_files()
        if files:
            st.subheader("Files in Collection:")
            for f in files:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.text(f)
                with col2:
                    if st.button("Delete", key=f"del_{f}"):
                        try:
                            graph.qdrant.delete_file(f)
                            st.success(f"Deleted {f}")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error: {e}")
        else:
            st.info("No files in collection.")

        st.divider()
        
        # Delete Collection
        if st.button("Delete Entire Collection", type="primary"):
            try:
                graph.qdrant.delete_collection()
                st.success("Collection deleted and recreated.")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

    pdf_file = st.file_uploader("Upload PDF for RAG", type=["pdf"])
    
    if st.button("Ingest PDF"):
        if pdf_file:
            with st.spinner("Ingesting PDF..."):
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
                tmp.write(pdf_file.read())
                tmp.flush()
                pdf_path = tmp.name
                
                try:
                    fname = pdf_file.name
                    resp = graph.handle_input("", pdf_path=pdf_path, filename=fname)
                    if resp["type"] == "info":
                        st.success(resp["payload"])
                        time.sleep(1) # Short delay to let user see success message
                        st.rerun()
                except Exception as e:
                    st.error(f"Error ingesting PDF: {e}")
        else:
            st.warning("Please upload a PDF first.")

    user_input = st.text_input("Enter your question (or 'weather in <city>')", "")
    if st.button("Send"):
        if not user_input:
            st.warning("Enter a question.")
        else:
            try:
                # We don't pass pdf_path here anymore, assuming it's already ingested or user just wants to query
                resp = graph.handle_input(user_input)
                if resp["type"] == "weather":
                    p = resp["payload"]
                    st.subheader(f"Weather — {p['location']}")
                    st.write(f"Temperature (°C): {p['temp_c']}")
                    st.write(f"Feels like (°C): {p['feels_like']}")
                    st.write(f"Condition: {p['weather']}")
                elif resp["type"] == "info":
                     st.success(resp["payload"])
                else:
                    st.subheader("Answer")
                    st.write(resp["payload"]["answer"])
            except Exception as e:
                logger.exception("Error")
                st.error(f"Error: {e}")

if __name__ == "__main__":
    main()
