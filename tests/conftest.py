import os

# Keep unit tests offline: no model downloads from the scope guardrail or the LLM.
os.environ.setdefault("GUARDRAIL_SEMANTIC_SCOPE", "false")
os.environ.setdefault("LLM_BACKEND", "mock")
os.environ.setdefault("CACHE_ENABLED", "false")
