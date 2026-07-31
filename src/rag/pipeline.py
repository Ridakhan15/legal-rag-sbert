from typing import Dict, List, Optional
import time
import logging

from src.retrieval.retriever import DocumentRetriever
from src.rag.llm_client import LLMClient
from src.rag.semantic_cache import SemanticCache
from src.rag.query_understanding import QueryUnderstanding, QueryIntent
from src.rag.guardrails import Guardrails
from src.utils.tracing import traceable
from src.config import config

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    End-to-end RAG pipeline.

    Adds three production layers on top of retrieval + generation:
      - guardrails: blocks unsafe/malformed input, flags ungrounded output
      - query understanding: classifies intent, routes top_k, catches
        out-of-scope questions before they hit retrieval
      - semantic cache: returns a cached answer for queries that are
        semantically close to ones already answered

    Every layer is a toggle (enable_cache / enable_guardrails) so it's
    easy to A/B or disable in eval scripts.
    """

    def __init__(
        self,
        retriever: DocumentRetriever = None,
        llm_client: LLMClient = None,
        enable_cache: bool = True,
        enable_guardrails: bool = True,
    ):
        self.retriever = retriever or DocumentRetriever()
        self.llm_client = llm_client or LLMClient()
        self.query_understanding = QueryUnderstanding()
        self.guardrails = Guardrails() if enable_guardrails else None
        self.cache = SemanticCache(self.retriever.embedder) if enable_cache else None

    @traceable(name="rag_pipeline_query", run_type="chain")
    def query(
        self,
        question: str,
        top_k: int = None,
        return_sources: bool = True,
        return_metadata: bool = False,
    ) -> Dict:
        start_time = time.time()
        logger.info(f"Query: {question}")

        # --- Guardrail: input ---
        if self.guardrails:
            allowed, reason = self.guardrails.check_input(question)
            if not allowed:
                logger.warning(f"Guardrail blocked query: {reason}")
                return {
                    "answer": f"I can't process this request: {reason}",
                    "question": question,
                    "sources": [],
                    "metadata": {"blocked": True, "reason": reason, "total_time": time.time() - start_time},
                }

        # --- Semantic cache ---
        if self.cache:
            cached = self.cache.get(question)
            if cached is not None:
                if return_metadata:
                    cached.setdefault("metadata", {})["total_time"] = time.time() - start_time
                return cached

        # --- Query understanding ---
        analysis = self.query_understanding.classify(question)
        if analysis.intent == QueryIntent.OUT_OF_SCOPE:
            return {
                "answer": "This looks outside the scope of the indexed contracts — I can only answer "
                          "questions about the documents in the index.",
                "question": question,
                "sources": [],
                "metadata": {"intent": analysis.intent.value, "total_time": time.time() - start_time},
            }
        effective_top_k = top_k or analysis.top_k_override

        retrieved_docs = self.retriever.retrieve(question, top_k=effective_top_k)

        if not retrieved_docs:
            return {
                "answer": "I couldn't find any relevant information to answer your question.",
                "sources": [],
                "metadata": {"num_sources": 0, "retrieval_time": time.time() - start_time},
            }

        retrieval_time = time.time() - start_time
        context = self.retriever.get_context(question, top_k=effective_top_k)

        gen_start = time.time()
        answer = self.llm_client.generate_answer(question, context)
        generation_time = time.time() - gen_start

        # --- Guardrail: output groundedness ---
        groundedness = self.guardrails.check_output(answer, context) if self.guardrails else None
        if groundedness and groundedness["flag"]:
            answer += (
                "\n\n_Note: this answer may not be fully grounded in the retrieved contract "
                "text — verify against the source clauses below._"
            )

        total_time = time.time() - start_time

        response = {"answer": answer, "question": question}

        if return_sources:
            response["sources"] = [
                {
                    "text": doc["text"][:200] + "...",
                    "source_file": doc["source_file"],
                    "chunk_id": doc["chunk_id"],
                    "similarity_score": float(score),
                }
                for doc, score in retrieved_docs
            ]

        if return_metadata:
            response["metadata"] = {
                "num_sources": len(retrieved_docs),
                "retrieval_time": retrieval_time,
                "generation_time": generation_time,
                "total_time": total_time,
                "avg_similarity": sum(s for _, s in retrieved_docs) / len(retrieved_docs),
                "intent": analysis.intent.value,
                "cache_hit": False,
            }
            if groundedness:
                response["metadata"]["groundedness"] = groundedness

        if self.cache:
            self.cache.set(question, response)

        return response

    def cache_stats(self) -> Dict:
        return self.cache.stats() if self.cache else {"enabled": False}
