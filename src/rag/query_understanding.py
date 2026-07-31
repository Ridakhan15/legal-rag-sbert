"""
Lightweight query understanding.

Classifies a query's intent *before* retrieval so the pipeline can:
  - route to a different top_k depending on what's being asked
    (a definition needs 2-3 chunks; a summary needs many more)
  - short-circuit clearly out-of-scope questions before burning a
    retrieval + generation call on them

This uses a keyword/regex classifier rather than an LLM call, which
keeps it free and near-zero latency. Swap `classify()`'s body for an
LLM-based classifier later if you want fuzzier intent detection — the
rest of the pipeline only depends on the `QueryAnalysis` shape.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Optional
import re
import logging

logger = logging.getLogger(__name__)


class QueryIntent(str, Enum):
    DEFINITION = "definition"        # "what is / define / meaning of"
    CLAUSE_LOOKUP = "clause_lookup"  # "what does the contract say about X" (default)
    COMPARISON = "comparison"        # "difference between X and Y"
    SUMMARIZATION = "summarization"  # "summarize", "give an overview"
    OUT_OF_SCOPE = "out_of_scope"    # not about the indexed documents at all


@dataclass
class QueryAnalysis:
    intent: QueryIntent
    top_k_override: Optional[int] = None
    confidence: float = 1.0


_DEFINITION_PAT = re.compile(r"\b(what is|what are|define|meaning of|definition of)\b", re.I)
_COMPARISON_PAT = re.compile(r"\b(difference between|compare|versus|vs\.?)\b", re.I)
_SUMMARY_PAT = re.compile(r"\b(summarize|summary|overview|tl;?dr)\b", re.I)
_OFF_TOPIC_PAT = re.compile(r"\b(weather|joke|recipe|movie recommendation|sports score|write me a poem)\b", re.I)


class QueryUnderstanding:
    def classify(self, query: str) -> QueryAnalysis:
        q = query.strip()

        if _OFF_TOPIC_PAT.search(q):
            logger.info("Query classified OUT_OF_SCOPE: '%s'", q)
            return QueryAnalysis(intent=QueryIntent.OUT_OF_SCOPE, confidence=0.9)

        if _COMPARISON_PAT.search(q):
            return QueryAnalysis(intent=QueryIntent.COMPARISON, top_k_override=8, confidence=0.8)

        if _SUMMARY_PAT.search(q):
            return QueryAnalysis(intent=QueryIntent.SUMMARIZATION, top_k_override=10, confidence=0.8)

        if _DEFINITION_PAT.search(q):
            return QueryAnalysis(intent=QueryIntent.DEFINITION, top_k_override=3, confidence=0.7)

        return QueryAnalysis(intent=QueryIntent.CLAUSE_LOOKUP, confidence=0.6)
