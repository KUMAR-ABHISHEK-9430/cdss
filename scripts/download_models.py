"""
Pre-download all models the pipeline uses into the Hugging Face cache.

Usage:
    python scripts/download_models.py               # everything
    python scripts/download_models.py --skip-llm    # encoders only
    python scripts/download_models.py --only embedding reranker
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings  # noqa: E402


def _snapshot(repo_id: str) -> None:
    from huggingface_hub import snapshot_download

    print(f"  [↓] {repo_id}")
    path = snapshot_download(
        repo_id,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "*.py", "*.tiktoken"],
    )
    print(f"  [✓] cached at {path}")


def download_spacy_model() -> None:
    try:
        import spacy

        spacy.load("en_core_web_sm")
        print("  [✓] spaCy en_core_web_sm already installed")
    except OSError:
        print("  [↓] spaCy en_core_web_sm")
        subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)


TARGETS = {
    "embedding": lambda: _snapshot(settings.models.embedding_model),
    "reranker": lambda: _snapshot(settings.models.reranker_model),
    "nli": lambda: _snapshot(settings.models.nli_model),
    "llm": lambda: _snapshot(settings.llm.model),
    "spacy": download_spacy_model,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-fetch all models used by the Clinical RAG pipeline")
    parser.add_argument("--skip-llm", action="store_true", help="Skip the generation LLM (largest download)")
    parser.add_argument("--only", nargs="+", choices=sorted(TARGETS), help="Download only these targets")
    args = parser.parse_args()

    names = args.only or [n for n in TARGETS if not (args.skip_llm and n == "llm")]
    print("=" * 60)
    print("  Clinical RAG — model pre-fetch")
    print("=" * 60)
    for name in names:
        TARGETS[name]()
    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
