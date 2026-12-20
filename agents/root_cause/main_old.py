"""Root Cause Agent — Owner: Member 3.

LLM-reasoning step grounded in structured evidence (never free generation):
the prompt lists only the classifier's defect call, the similarity agent's
retrieved cases + their known root causes, and any machine metadata. Falls
back to a deterministic majority-vote over similar cases when no
GROQ_API_KEY is set, so the pipeline still runs offline during development.

Confidence calibration: rather than trusting the LLM's self-reported number
outright, we blend it with how much the retrieved similar cases agree with
each other and with the LLM's answer — an approach carried over from prior
calibration/abstention work (see PROJECT_HANDOFF.md team context).
"""
import json
import os
from collections import Counter

from groq import Groq

MODEL = "llama-3.3-70b-versatile"

PROMPT_TEMPLATE = """You are a root-cause analyst for an industrial defect detection system.
Given the structured evidence below, infer the most likely root cause.

Defect type: {defect_type} (confidence {defect_confidence})
Machine metadata: {metadata}

Similar historical cases (most similar first):
{similar_cases_text}

Respond with strict JSON only, no prose outside the JSON:
{{
  "root_cause": "short phrase",
  "confidence": 0.0-1.0,
  "supporting_evidence": ["point 1", "point 2"],
  "recommended_action": "short phrase",
  "priority": "Low" | "Medium" | "High"
}}
Ground your answer in the evidence above. If similar cases disagree on root
cause, say so in supporting_evidence and lower your confidence accordingly.
"""


def _format_similar_cases(similar_cases: list[dict]) -> str:
    if not similar_cases:
        return "(none found)"
    lines = []
    for c in similar_cases:
        lines.append(
            f"- {c['case_id']} ({c['defect_type']}, similarity {c['similarity_score']}): "
            f"known root cause = {c.get('known_root_cause') or 'unknown'}"
        )
    return "\n".join(lines)


def _agreement_rate(similar_cases: list[dict], root_cause: str) -> float:
    known = [c.get("known_root_cause") for c in similar_cases if c.get("known_root_cause")]
    if not known:
        return 0.5
    matches = sum(1 for k in known if k.strip().lower() == root_cause.strip().lower())
    return matches / len(known)


def _fallback_root_cause(similar_cases: list[dict]) -> dict:
    """Deterministic majority vote, used when no LLM API key is configured."""
    known = [c.get("known_root_cause") for c in similar_cases if c.get("known_root_cause")]
    if not known:
        return {
            "root_cause": "Insufficient historical data to infer root cause",
            "root_cause_confidence": 0.2,
            "supporting_evidence": ["No similar historical cases with a known root cause were found."],
            "recommended_action": "Escalate for manual inspection",
            "priority": "Medium",
        }
    top_cause = max(set(known), key=known.count)
    agreement = _agreement_rate(similar_cases, top_cause)
    return {
        "root_cause": top_cause,
        "root_cause_confidence": round(0.4 + 0.5 * agreement, 3),
        "supporting_evidence": [
            f"{known.count(top_cause)}/{len(known)} similar cases share this root cause.",
        ],
        "recommended_action": "Inspect the flagged process stage and cross-check against the matched cases.",
        "priority": "High" if agreement > 0.6 else "Medium",
    }


def run_root_cause(detector_output: dict, classifier_output: dict, similarity_output: dict) -> dict:
    """Matches the Root Cause Agent output contract in docs/interfaces.md."""
    similar_cases = similarity_output.get("similar_cases", [])
    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        return _fallback_root_cause(similar_cases)

    prompt = PROMPT_TEMPLATE.format(
        defect_type=classifier_output.get("defect_type"),
        defect_confidence=classifier_output.get("defect_confidence"),
        metadata=json.dumps(detector_output.get("raw_metadata") or {}),
        similar_cases_text=_format_similar_cases(similar_cases),
    )

    try:
        client = Groq(api_key=api_key)
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        parsed = json.loads(resp.choices[0].message.content)
    except Exception:
        return _fallback_root_cause(similar_cases)

    llm_confidence = float(parsed.get("confidence", 0.5))
    agreement = _agreement_rate(similar_cases, parsed.get("root_cause", ""))
    calibrated_confidence = round(0.6 * llm_confidence + 0.4 * agreement, 3)

    return {
        "root_cause": parsed.get("root_cause", "Unknown"),
        "root_cause_confidence": calibrated_confidence,
        "supporting_evidence": parsed.get("supporting_evidence", []),
        "recommended_action": parsed.get("recommended_action", "Escalate for manual inspection"),
        "priority": parsed.get("priority", "Medium"),
    }


if __name__ == "__main__":
    fake_detector_output = {"raw_metadata": {"machine_id": "M-01", "component": "gear"}}
    fake_classifier_output = {"defect_type": "Crack", "defect_confidence": 0.9}
    fake_similarity_output = {
        "similar_cases": [
            {"case_id": "C-2331", "defect_type": "Gear Tooth Crack", "similarity_score": 0.92,
             "known_root_cause": "Overheating during Heat Treatment"},
        ]
    }
    print(json.dumps(run_root_cause(fake_detector_output, fake_classifier_output, fake_similarity_output), indent=2))
