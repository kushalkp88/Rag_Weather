# neuradynamics/rag/retriever.py

from neuradynamics.storage.qdrant import QdrantHelper
from neuradynamics.core.llm_client import (
    get_embedding,
    simple_prompt_answer
)
from neuradynamics.config import settings
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class RAGService:
    """
    Retrieval-Augmented Generation (RAG) service.
    1. Retrieves relevant chunks from Qdrant.
    2. If similarity is high → use context.
       If similarity is low → fallback to pure LLM answer.
    """

    def __init__(self, qdrant_helper: QdrantHelper = None):
        self.qdrant = qdrant_helper or QdrantHelper()
        # similarity threshold (0.0–1.0)
        self.min_score = 0.25

    # ---------------------------
    # RETRIEVE FROM QDRANT
    # ---------------------------
    def retrieve(self, query: str, top_k: int = 4) -> List[Dict]:
        vec = get_embedding(query)
        hits = self.qdrant.search(vec, limit=top_k)

        docs = []
        for h in hits:
            payload = h.get("payload", {})
            text = payload.get("text", "")
            score = h.get("score", 0.0)

            docs.append({
                "id": h.get("id"),
                "text": text,
                "score": score
            })

        return docs

    # ---------------------------
    # GENERATE ANSWER
    # ---------------------------
    def answer(self, query: str) -> Dict:
        docs = self.retrieve(query, top_k=4)

        # ---------------------------------------
        # 💡 Fallback Logic: If no good context → LLM only
        # ---------------------------------------
        if not docs or docs[0]["score"] < self.min_score:
            logger.info("Fallback: No relevant RAG docs — using LLM directly.")

            pure_answer = simple_prompt_answer(
                system_prompt="You are a helpful AI assistant.",
                user_prompt=query
            )

            return {
                "answer": pure_answer,
                "sources": []
            }

        # ---------------------------------------
        # Build RAG context
        # ---------------------------------------
        context_parts = []
        for d in docs:
            context_parts.append(f"[score={d['score']:.3f}]\n{d['text']}")

        context = "\n\n---\n\n".join(context_parts)

        system_msg = (
            "You are a helpful AI assistant. You have been provided with context information. "
            "If the context is relevant to the user's question, use it to answer. "
            "If the context is NOT relevant or does not contain the answer, IGNORE the context and answer from your own general knowledge. "
            "DO NOT refuse to answer. DO NOT say 'The provided context does not contain...'. Just answer the question directly."
        )

        prompt = (
            f"Context:\n{context}\n\n"
            f"User Question: {query}\n\n"
            f"Answer the question. If the context is not helpful, answer from your own knowledge."
        )

        rag_answer = simple_prompt_answer(
            system_prompt=system_msg,
            user_prompt=prompt
        )

        return {
            "answer": rag_answer,
            "sources": docs
        }

    # ---------------------------
    # AGENTIC TOOLS
    # ---------------------------
    def grade_documents(self, query: str, docs: List[Dict]) -> List[Dict]:
        """
        Filters documents by relevance using the LLM.
        Returns only the relevant documents.
        """
        relevant_docs = []
        for d in docs:
            system_msg = (
                "You are a grader assessing relevance of a retrieved document to a user question. "
                "If the document contains keywords or semantic meaning related to the question, grade it as RELEVANT. "
                "Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."
            )
            user_msg = f"Retrieved document: \n\n {d['text']} \n\n User question: {query}"
            
            grade = simple_prompt_answer(
                system_prompt=system_msg,
                user_prompt=user_msg
            )
            
            if "yes" in grade.lower():
                relevant_docs.append(d)
        
        return relevant_docs

    def rewrite_query(self, query: str) -> str:
        """
        Rewrites the query to be more specific or broader to improve retrieval.
        """
        system_msg = (
            "You are a question re-writer that converts an input question to a better version that is optimized "
            "for vectorstore retrieval. Look at the input and try to reason about the underlying semantic intent / meaning."
        )
        user_msg = f"Initial question: {query} \n Formulate an improved question."
        
        return simple_prompt_answer(
            system_prompt=system_msg,
            user_prompt=user_msg
        )
