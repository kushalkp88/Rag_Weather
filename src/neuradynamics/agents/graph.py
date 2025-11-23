# neuradynamics/agents/graph.py
from neuradynamics.rag.chunking import chunk_pdf_text
from neuradynamics.storage.qdrant import QdrantHelper
from neuradynamics.rag.retriever import RAGService
from neuradynamics.core.llm_client import get_embeddings_for_texts
from neuradynamics.config import settings
import requests
import logging

logger = logging.getLogger(__name__)

class SimpleGraph:
    def __init__(self):
        self.qdrant = QdrantHelper()
        self.rag = RAGService()

    def decision_node(self, user_input: str):
        lc = user_input.lower()
        if "weather" in lc or "temperature" in lc or "forecast" in lc:
            return "weather"
        return "pdf"

    def weather_node(self, location: str):
        api_key = settings.OPENWEATHER_API_KEY
        if not api_key:
            raise ValueError("OPENWEATHER_API_KEY not set")
        params = {"q": location, "appid": api_key, "units": "metric"}
        r = requests.get("https://api.openweathermap.org/data/2.5/weather", params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        summary = {
            "location": f"{data.get('name')}, {data.get('sys', {}).get('country')}",
            "temp_c": data.get("main", {}).get("temp"),
            "feels_like": data.get("main", {}).get("feels_like"),
            "weather": data.get("weather", [{}])[0].get("description"),
        }
        return summary

    def ingest_pdf(self, pdf_path: str, filename: str = "unknown.pdf"):
        # Check if file already exists
        existing_files = self.qdrant.list_files()
        if filename in existing_files:
            logger.info(f"File '{filename}' already exists in collection. Skipping ingestion.")
            return 0

        docs = chunk_pdf_text(pdf_path)
        texts = [d["text"] for d in docs]
        embeddings = get_embeddings_for_texts(texts)
        to_upsert = []
        for d, vec, text in zip(docs, embeddings, texts):
            metadata = d.get("metadata", {})
            metadata["filename"] = filename
            to_upsert.append({"id": d["id"], "vector": vec, "payload": {"text": text, "metadata": metadata}})
        self.qdrant.upsert_documents(to_upsert)
        return len(to_upsert)

    def rag_query(self, question: str):
        """
        Agentic RAG with Self-Correction Loop.
        1. Retrieve
        2. Grade
        3. If bad -> Rewrite -> Retry
        """
        current_query = question
        retries = 0
        max_retries = 3
        
        while retries < max_retries:
            logger.info(f"Attempt {retries+1}: Query='{current_query}'")
            
            # 1. Retrieve
            docs = self.rag.retrieve(current_query)
            
            # 2. Grade
            relevant_docs = self.rag.grade_documents(current_query, docs)
            
            if relevant_docs:
                logger.info(f"Found {len(relevant_docs)} relevant docs. Generating answer.")
                # Use only relevant docs for the answer
                # We need to manually construct the answer dict since rag.answer does retrieval internally
                # Let's reuse rag.answer but we need to inject the docs.
                # Actually, rag.answer does retrieval. We should probably refactor rag.answer 
                # or just manually call the generation part.
                # For simplicity, let's just call rag.answer with the CURRENT query if we trust it,
                # but rag.answer will re-retrieve.
                # Better: Let's manually construct the context and call simple_prompt_answer like rag.answer does.
                
                context_parts = [f"[score={d['score']:.3f}]\n{d['text']}" for d in relevant_docs]
                context = "\n\n---\n\n".join(context_parts)
                
                system_msg = (
                    "You are a helpful AI assistant. You have been provided with context information. "
                    "If the context is relevant to the user's question, use it to answer. "
                    "If the context is NOT relevant or does not contain the answer, IGNORE the context and answer from your own general knowledge. "
                    "DO NOT refuse to answer. DO NOT say 'The provided context does not contain...'. Just answer the question directly."
                )
                prompt = (
                    f"Context:\n{context}\n\n"
                    f"User Question: {question}\n\n" # Use original question for answer generation
                    f"Answer the question. If the context is not helpful, answer from your own knowledge."
                )
                
                from neuradynamics.core.llm_client import simple_prompt_answer
                rag_answer = simple_prompt_answer(system_prompt=system_msg, user_prompt=prompt)
                
                return {
                    "answer": rag_answer,
                    "sources": relevant_docs
                }
            
            else:
                logger.info("No relevant docs found. Rewriting query...")
                current_query = self.rag.rewrite_query(current_query)
                retries += 1
        
        # Fallback if max retries reached
        logger.info("Max retries reached. Falling back to original query with LLM only.")
        return self.rag.answer(question)

    def handle_input(self, user_input, pdf_path=None, filename=None):
        # Weather node - check if weather-related keywords are in the query
        user_lower = user_input.lower()
        if "weather" in user_lower or "temperature" in user_lower or "forecast" in user_lower:
            # Extract location - try to find city name after "in" or just use everything after "weather"
            location = user_input
            if " in " in user_lower:
                location = user_input.split(" in ", 1)[1].strip()
            elif user_lower.startswith("weather"):
                location = user_input.replace("weather", "", 1).strip()
            else:
                # For queries like "what is the weather in bangalore", extract after "weather"
                parts = user_input.lower().split("weather", 1)
                if len(parts) > 1:
                    remainder = parts[1].strip()
                    if " in " in remainder:
                        location = remainder.split(" in ", 1)[1].strip()
                    else:
                        location = remainder.strip()
            
            return {"type": "weather", "payload": self.weather_node(location)}

        ingestion_msg = ""
        # PDF ingestion only if a PDF IS provided
        if pdf_path is not None:
            count = self.ingest_pdf(pdf_path, filename=filename or "uploaded.pdf")
            if count > 0:
                ingestion_msg = f"PDF '{filename}' ingested successfully! "
            else:
                ingestion_msg = f"PDF '{filename}' already exists. "

        # If user asks a question, run RAG query
        if user_input:
            rag_result = self.rag_query(user_input)
            # Prepend ingestion message if any
            if ingestion_msg:
                rag_result["answer"] = ingestion_msg + "\n\n" + rag_result["answer"]
            return {"type": "pdf", "payload": rag_result}
        
        # If only PDF uploaded and no question
        if ingestion_msg:
             return {"type": "info", "payload": ingestion_msg}

        return {"type": "info", "payload": "Please enter a question."}
