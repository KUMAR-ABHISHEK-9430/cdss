"""
Memory Management Utilities for Sequential Model Loading

The ingestion pipeline loads heavy ML models (Docling, PubMedBERT).
To avoid OOM on machines with limited RAM, we load one model at a time
and explicitly free memory between stages.

Trade-off: Slower pipeline (model load/unload overhead) vs. much lower peak RAM.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


def free_memory() -> None:
    """Force garbage collection and clear GPU cache if available."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.debug("gpu_cache_cleared")
    except ImportError:
        pass
    logger.debug("memory_freed")


@contextmanager
def model_scope(
    load_fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Generator[Any, None, None]:
    """
    Context manager that loads a model, yields it, then unloads and frees memory.

    Usage:
        with model_scope(load_my_model, "model_name") as model:
            results = model.predict(data)
        # model is deleted and memory is freed here

    Args:
        load_fn: Callable that returns the loaded model/object.
        *args, **kwargs: Passed to load_fn.

    Yields:
        The loaded model object.
    """
    logger.info("loading_model", loader=load_fn.__name__)
    model = load_fn(*args, **kwargs)
    try:
        yield model
    finally:
        logger.info("unloading_model", loader=load_fn.__name__)
        del model
        free_memory()


def log_memory_usage() -> None:
    """Log current process memory usage (useful for debugging)."""
    try:
        import psutil
        process = psutil.Process()
        mem_info = process.memory_info()
        logger.info(
            "memory_usage",
            rss_mb=round(mem_info.rss / 1024 / 1024, 1),
            vms_mb=round(mem_info.vms / 1024 / 1024, 1),
        )
    except ImportError:
        pass


def resolve_device(preference: str = "auto") -> str:
    """Map "auto" to cuda/cpu; explicit values pass through."""
    if preference and preference != "auto":
        return preference
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
