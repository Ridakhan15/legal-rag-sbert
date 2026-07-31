"""
Guardrails for the RAG pipeline.

Two checks:
  1. Input guardrail — block empty/oversized/prompt-injection-shaped
     queries before they reach retrieval or the LLM.
  2. Output guardrail — a cheap groundedness check: what fraction of
     the answer's content words also appear in the retrieved context.
     Low overlap doesn't block the response (short answers legitimately
     have low word overlap sometimes) — it flags it so the pipeline can
     attach a disclaimer, and RAGAS faithfulness scoring (already in
     this repo's evaluation suite) remains the ground truth for
     rigorous scoring during offline eval.
"""
from typing import Dict, Tuple
import re
import logging

logger = logging.getLogger(__name__)

_INJECTION_PAT = re.compile(
    r"\b(ignore (all|the|previous) instructions|jailbreak|reveal (the )?system prompt|act as (?:a|an) )\b",
    re.I,
)


class Guardrails:
    def __init__(self, min_faithfulness_overlap: float = 0.15, max_query_length: int = 2000):
        self.min_overlap = min_faithfulness_overlap
        self.max_query_length = max_query_length

    def check_input(self, query: str) -> Tuple[bool, str]:
        """Returns (is_allowed, reason_if_blocked)."""
        if not query or not query.strip():
            return False, "Empty query."
        if len(query) > self.max_query_length:
            return False, "Query exceeds maximum length."
        if _INJECTION_PAT.search(query):
            logger.warning("Guardrail blocked a likely prompt-injection query")
            return False, "Query looks like a prompt-injection attempt rather than a document question."
        return True, ""

    def check_output(self, answer: str, context: str) -> Dict:
        """Cheap groundedness check — flags, doesn't block."""
        if not context:
            return {"grounded": False, "overlap_ratio": 0.0, "flag": True}

        answer_words = {w.lower() for w in re.findall(r"[a-zA-Z]{4,}", answer)}
        context_words = {w.lower() for w in re.findall(r"[a-zA-Z]{4,}", context)}

        if not answer_words:
            return {"grounded": True, "overlap_ratio": 1.0, "flag": False}

        overlap = len(answer_words & context_words) / len(answer_words)
        flag = overlap < self.min_overlap

        if flag:
            logger.warning("Guardrail: low groundedness (%.2f) for generated answer", overlap)

        return {"grounded": not flag, "overlap_ratio": round(overlap, 3), "flag": flag}
