"""
Model Download Script — Downloads all required ML models for the Clinical RAG pipeline.

Models:
  1. BAAI/bge-large-en-v1.5          — Dense embedding (1024-dim)
  2. BAAI/bge-reranker-large         — Cross-encoder reranker
  3. microsoft/deberta-v3-large-mnli — NLI entailment checker
  4. BioMistral/BioMistral-7B        — Clinical LLM (GGUF for local inference)
  5. aaditya/Llama3-OpenBioLLM-8B    — [COMMENTED OUT] Alternative clinical LLM

Usage:
    python scripts/download_models.py [--models-dir ./models] [--skip-llm]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def download_embedding_model(models_dir: Path) -> None:
    """Download BAAI/bge-large-en-v1.5 — Dense embedding model (1024-dim).

    Size: ~1.3 GB
    Used for: Encoding clinical text chunks into dense vectors for Qdrant.
    """
    from sentence_transformers import SentenceTransformer

    model_name = "BAAI/bge-large-en-v1.5"
    save_path = models_dir / "bge-large-en-v1.5"

    if save_path.exists() and any(save_path.iterdir()):
        print(f"  [~] Already exists: {save_path}")
        return

    print(f"  [↓] Downloading {model_name} (~1.3 GB)...")
    model = SentenceTransformer(model_name)
    model.save(str(save_path))
    print(f"  [✓] Saved to {save_path}")


def download_reranker_model(models_dir: Path) -> None:
    """Download BAAI/bge-reranker-large — Cross-encoder reranker.

    Size: ~1.3 GB
    Used for: Reranking fused dense+sparse retrieval candidates.
    Threshold: Score >= 0.65 to proceed with generation.
    """
    from sentence_transformers import CrossEncoder

    model_name = "BAAI/bge-reranker-large"
    save_path = models_dir / "bge-reranker-large"

    if save_path.exists() and any(save_path.iterdir()):
        print(f"  [~] Already exists: {save_path}")
        return

    print(f"  [↓] Downloading {model_name} (~1.3 GB)...")
    model = CrossEncoder(model_name)
    model.save(str(save_path))
    print(f"  [✓] Saved to {save_path}")


def download_nli_model(models_dir: Path) -> None:
    """Download microsoft/deberta-v3-large-mnli — NLI entailment checker.

    Size: ~1.7 GB
    Used for: Hallucination audit — verifying generated claims are entailed
    by retrieved context. Threshold: >= 0.98 entailment probability.
    """
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    model_name = "microsoft/deberta-v3-large-mnli"
    save_path = models_dir / "deberta-v3-large-mnli"

    if save_path.exists() and any(save_path.iterdir()):
        print(f"  [~] Already exists: {save_path}")
        return

    print(f"  [↓] Downloading {model_name} (~1.7 GB)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    tokenizer.save_pretrained(str(save_path))
    model.save_pretrained(str(save_path))
    print(f"  [✓] Saved to {save_path}")


def download_biomistral_model(models_dir: Path) -> None:
    """Download BioMistral/BioMistral-7B — Clinical LLM.

    Size: ~4.1 GB (Q4_K_M GGUF quantized) / ~14 GB (full precision)
    Used for: Grounded clinical text generation with citation enforcement.

    Note: Downloads the HuggingFace model weights. For GGUF quantized versions
    suitable for llama.cpp / Ollama, use the GGUF variant or quantize separately.
    """
    from transformers import AutoTokenizer, AutoModelForCausalLM

    model_name = "BioMistral/BioMistral-7B"
    save_path = models_dir / "BioMistral-7B"

    if save_path.exists() and any(save_path.iterdir()):
        print(f"  [~] Already exists: {save_path}")
        return

    print(f"  [↓] Downloading {model_name} (~14 GB full precision)...")
    print(f"      TIP: For local inference, consider using a GGUF quantized version instead.")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
    )
    tokenizer.save_pretrained(str(save_path))
    model.save_pretrained(str(save_path))
    print(f"  [✓] Saved to {save_path}")


# =============================================================================
# COMMENTED OUT: aaditya/Llama3-OpenBioLLM-8B
# Alternative clinical LLM fine-tuned on medical data.
# Size: ~16 GB (full precision) / ~4.5 GB (Q4_K_M GGUF)
# Uncomment and run when ready to evaluate this model.
# =============================================================================
#
# def download_openbiollm_model(models_dir: Path) -> None:
#     """Download aaditya/Llama3-OpenBioLLM-8B — Alternative Clinical LLM.
#
#     Size: ~16 GB (full precision) / ~4.5 GB (Q4_K_M GGUF)
#     Used for: Alternative to BioMistral for clinical generation.
#     Based on Llama-3 architecture, fine-tuned on biomedical datasets.
#
#     Requires: HuggingFace access token (gated model).
#     """
#     from transformers import AutoTokenizer, AutoModelForCausalLM
#
#     model_name = "aaditya/Llama3-OpenBioLLM-8B"
#     save_path = models_dir / "Llama3-OpenBioLLM-8B"
#
#     if save_path.exists() and any(save_path.iterdir()):
#         print(f"  [~] Already exists: {save_path}")
#         return
#
#     print(f"  [↓] Downloading {model_name} (~16 GB full precision)...")
#     print(f"      NOTE: This is a gated model. Ensure you have accepted the license")
#     print(f"      and set your HF_TOKEN environment variable.")
#
#     hf_token = os.environ.get("HF_TOKEN")
#     if not hf_token:
#         print(f"  [!] WARNING: HF_TOKEN not set. Download may fail for gated model.")
#
#     tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name,
#         torch_dtype="auto",
#         low_cpu_mem_usage=True,
#         token=hf_token,
#     )
#     tokenizer.save_pretrained(str(save_path))
#     model.save_pretrained(str(save_path))
#     print(f"  [✓] Saved to {save_path}")


def download_pubmedbert_model(models_dir: Path) -> None:
    """Download pritamdeka/S-PubMedBert-MS-MARCO — Alternative biomedical embedding.

    Size: ~440 MB
    Used for: Alternative dense embedding model trained on biomedical abstracts.
    Can be swapped with bge-large-en-v1.5 for domain-specific experiments.
    """
    from sentence_transformers import SentenceTransformer

    model_name = "pritamdeka/S-PubMedBert-MS-MARCO"
    save_path = models_dir / "S-PubMedBert-MS-MARCO"

    if save_path.exists() and any(save_path.iterdir()):
        print(f"  [~] Already exists: {save_path}")
        return

    print(f"  [↓] Downloading {model_name} (~440 MB)...")
    model = SentenceTransformer(model_name)
    model.save(str(save_path))
    print(f"  [✓] Saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Download all ML models required for the Clinical RAG pipeline."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=PROJECT_ROOT / "models",
        help="Directory to save downloaded models (default: ./models)",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip downloading large LLM models (BioMistral-7B). Useful for CI.",
    )
    parser.add_argument(
        "--only",
        type=str,
        choices=["embedding", "reranker", "nli", "biomistral", "pubmedbert"],
        help="Download only a specific model.",
    )

    args = parser.parse_args()
    models_dir = args.models_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"=" * 70)
    print(f"Medical RAG — Model Downloader")
    print(f"Save directory: {models_dir}")
    print(f"=" * 70)

    download_tasks = {
        "embedding": ("Dense Embedding (bge-large-en-v1.5)", download_embedding_model),
        "reranker": ("Cross-Encoder Reranker (bge-reranker-large)", download_reranker_model),
        "nli": ("NLI Entailment (DeBERTa-v3-large-mnli)", download_nli_model),
        "pubmedbert": ("PubMedBERT Embedding (S-PubMedBert-MS-MARCO)", download_pubmedbert_model),
        "biomistral": ("Clinical LLM (BioMistral-7B)", download_biomistral_model),
    }

    if args.only:
        tasks = {args.only: download_tasks[args.only]}
    elif args.skip_llm:
        tasks = {k: v for k, v in download_tasks.items() if k != "biomistral"}
    else:
        tasks = download_tasks

    for i, (key, (label, func)) in enumerate(tasks.items(), 1):
        print(f"\n[{i}/{len(tasks)}] {label}")
        try:
            func(models_dir)
        except Exception as e:
            print(f"  [✗] Failed: {e}")
            print(f"      You can retry with: python scripts/download_models.py --only {key}")

    print(f"\n{'=' * 70}")
    print(f"Download complete. Models saved to: {models_dir}")

    # Show size summary
    if models_dir.exists():
        total_size = sum(f.stat().st_size for f in models_dir.rglob("*") if f.is_file())
        print(f"Total size: {total_size / (1024**3):.2f} GB")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
