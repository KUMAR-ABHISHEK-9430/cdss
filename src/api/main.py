"""
FastAPI Application Entry Point — Phase 4 Task 4.14

Bootstraps the FastAPI application for the Medical RAG system.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Clinical RAG — Decision Support API",
        version="1.0.0",
        description=(
            "Asynchronous clinical decision support system grounded in statutory "
            "Indian Standard Treatment Workflows (ICMR), CDSCO regulations, and NLEM."
        ),
    )

    # CORS configuration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    from src.config import settings

    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )
