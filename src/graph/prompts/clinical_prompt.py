"""System and user prompts for grounded, extractive clinical answers."""

from __future__ import annotations

from typing import Any, Union

from src.models.retrieval import RetrievedParent

REFUSAL_SENTENCE = (
    "The provided authorized clinical guidelines do not contain sufficient evidence to answer this inquiry safely."
)

CLINICAL_SYSTEM_PROMPT = f"""You are a clinical decision support assistant for licensed medical practitioners in India.
Answer ONLY from the evidence items provided. Do not use outside knowledge.

Rules:
1. Write the answer as short bullet points ("- "). Each bullet states one fact taken from the evidence, \
staying as close to the evidence wording as possible.
2. End EVERY bullet with the citation of the evidence item it came from, copied exactly from that item's \
"Cite as" line, e.g. [SOURCE_ID: STW_stw_vol1_2019 | Dengue Fever (p. 46) | Page 46].
3. Copy drug names, doses, units, frequencies, durations and thresholds exactly as written in the evidence \
(keep the same number format, e.g. 6,00,000U stays 6,00,000U). Never convert, round or calculate. \
Keep abbreviations as written; do not expand or define them.
4. No introduction, no summary, no advice that is not in the evidence. Include contraindications, \
warnings and monitoring steps when the evidence states them.
5. If the evidence does not answer the question, reply with exactly this sentence and nothing else:
{REFUSAL_SENTENCE}"""


def _field(p: Union[dict[str, Any], RetrievedParent], name: str, default: Any = "") -> Any:
    return p.get(name, default) if isinstance(p, dict) else getattr(p, name, default)


def construct_clinical_prompt(
    query: str,
    retrieved_parents: list[Union[dict[str, Any], RetrievedParent]],
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) with the evidence items formatted for citation."""
    blocks: list[str] = []
    for i, p in enumerate(retrieved_parents, start=1):
        tier = _field(p, "evidence_tier", "")
        tier_label = getattr(tier, "label", None) or str(tier)
        blocks.append(
            f"### Evidence item {i}\n"
            f"Cite as: {_field(p, 'citation_tag')}\n"
            f"Evidence level: {tier_label}\n"
            f"{(_field(p, 'content') or '').strip()}\n"
        )

    user_prompt = (
        "EVIDENCE\n\n"
        + "\n".join(blocks)
        + f"\nQUESTION\n{query}\n\n"
        "Answer with cited bullet points following the rules."
    )
    return CLINICAL_SYSTEM_PROMPT, user_prompt
