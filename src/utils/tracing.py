"""
LangSmith tracing helper.

Set LANGCHAIN_TRACING_V2=true and LANGCHAIN_API_KEY in your .env to
enable tracing of retrieval, generation, and full pipeline runs —
gives you latency, token usage, and error visibility per query in the
LangSmith dashboard.

Without those env vars, `traceable` degrades to a no-op decorator, so
the rest of the code runs identically with zero LangSmith setup.
"""
import os
import logging

logger = logging.getLogger(__name__)

_TRACING_ENABLED = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"

if _TRACING_ENABLED:
    try:
        from langsmith import traceable  # noqa: F401
        logger.info("✅ LangSmith tracing enabled (project: %s)", os.getenv("LANGCHAIN_PROJECT", "default"))
    except ImportError:
        logger.warning("⚠️  LANGCHAIN_TRACING_V2=true but langsmith isn't installed. Run: pip install langsmith")

        def traceable(*dargs, **dkwargs):
            def wrap(fn):
                return fn
            return wrap
else:
    def traceable(*dargs, **dkwargs):
        def wrap(fn):
            return fn
        return wrap
