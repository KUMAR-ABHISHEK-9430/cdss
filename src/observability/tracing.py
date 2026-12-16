"""
OpenTelemetry Distributed Tracing — Phase 5 Task 5.3 / 5.6

Provides OpenTelemetry instrumentation for clinical RAG operations.
Tracks node latency, candidate counts, NLI scores, and safety flags.
Includes a graceful no-op fallback when OpenTelemetry SDK is not active.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Generator
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

# Check if OpenTelemetry is available
_OTEL_AVAILABLE = False
_tracer = None

try:
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider

    resource = Resource.create({"service.name": "clinical-rag", "service.version": "1.0.0"})
    provider = TracerProvider(resource=resource)
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer("clinical-rag")
    _OTEL_AVAILABLE = True
except Exception:
    _OTEL_AVAILABLE = False
    _tracer = None


def get_tracer():
    """Get the active OpenTelemetry tracer or None if unavailable."""
    return _tracer


@contextlib.contextmanager
def trace_span(
    name: str,
    attributes: dict[str, Any] | None = None,
) -> Generator[Any, None, None]:
    """
    Context manager to record an execution span with latency and attributes.

    Usage:
        with trace_span("retrieval.dense_search", {"top_k": 50}):
            # do work
    """
    start_time = time.perf_counter()
    span_attrs = dict(attributes or {})

    if _OTEL_AVAILABLE and _tracer is not None:
        with _tracer.start_as_current_span(name) as span:
            for k, v in span_attrs.items():
                span.set_attribute(str(k), str(v))
            try:
                yield span
            finally:
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                span.set_attribute("duration_ms", elapsed_ms)
    else:
        # Fallback lightweight span tracking
        try:
            yield None
        finally:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            logger.debug("trace_span_completed", span=name, elapsed_ms=round(elapsed_ms, 2), **span_attrs)


def traced_node(node_name: str) -> Callable:
    """Decorator to trace an async LangGraph node."""
    def decorator(func: Callable) -> Callable:
        async def wrapper(state: dict[str, Any], *args, **kwargs) -> dict[str, Any]:
            with trace_span(f"langgraph.node.{node_name}", {"query_length": len(state.get("query_raw", ""))}):
                return await func(state, *args, **kwargs)
        return wrapper
    return decorator
