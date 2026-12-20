"""Explainer Agent — Owner: UNASSIGNED (see docs/tasks.md).

Combines every upstream agent's confidence into one breakdown (deterministic,
never LLM-guessed — mirrors the "deterministic scoring, LLM explanation"
split used in the Food Label Detective project) and produces a short
human-readable summary. The LLM, when available, is only allowed to
paraphrase the already-computed state so the summary stays faithful by
construction; without an API key it falls back to a templated summary.
"""
import json
import os

from groq import Groq

MODEL = "llama-3.3-70b-versatile"

WEIGHTS = {
    "anomaly_detection": 0.25,
    "defect_classification": 0.25,
    "similarity_matching": 0.20,
    "root_cause_analysis": 0.30,
}

PROMPT_TEMPLATE = """Summarize this industrial defect report in 2-3 sentences for a
maintenance engineer. Use ONLY the facts below, do not invent anything.

Defect: {defect_type} (confidence {defect_confidence})
Root cause: {root_cause} (confidence {root_cause_confidence})
Recommended action: {recommended_action} (priority {priority})
Overall confidence: {overall_confidence}

Respond with plain text only, no markdown.
"""


def _confidence_breakdown(detector_output: dict, classifier_output: dict,
                           similarity_output: dict, root_cause_output: dict) -> dict:
    similar_cases = similarity_output.get("similar_cases", [])
    similarity_matching = (
        round(sum(c["similarity_score"] for c in similar_cases) / len(similar_cases), 3)
        if similar_cases else 0.0
    )
    signals = {
        "anomaly_detection": detector_output.get("anomaly_score", 0.0),
        "defect_classification": classifier_output.get("defect_confidence", 0.0),
        "similarity_matching": similarity_matching,
        "root_cause_analysis": root_cause_output.get("root_cause_confidence", 0.0),
    }
    overall = round(sum(signals[k] * WEIGHTS[k] for k in WEIGHTS), 3)
    return {**{k: round(v, 3) for k, v in signals.items()}, "overall_confidence": overall}


def _key_insights(detector_output: dict, classifier_output: dict,
                   similarity_output: dict, root_cause_output: dict) -> list[str]:
    insights = []
    if detector_output.get("anomaly_detected"):
        insights.append(
            f"Anomaly flagged with {detector_output.get('anomaly_score', 0):.0%} confidence."
        )
    insights.append(
        f"Classified as '{classifier_output.get('defect_type')}' "
        f"({classifier_output.get('defect_confidence', 0):.0%} confidence)."
    )
    n_cases = len(similarity_output.get("similar_cases", []))
    if n_cases:
        insights.append(f"Matched against {n_cases} similar historical case(s).")
    insights.append(
        f"Most likely root cause: '{root_cause_output.get('root_cause')}' "
        f"({root_cause_output.get('root_cause_confidence', 0):.0%} confidence), "
        f"priority {root_cause_output.get('priority')}."
    )
    return insights


def _fallback_summary(classifier_output: dict, root_cause_output: dict, overall_confidence: float) -> str:
    return (
        f"Detected '{classifier_output.get('defect_type')}' with likely root cause "
        f"'{root_cause_output.get('root_cause')}'. Recommended action: "
        f"{root_cause_output.get('recommended_action')} (priority: {root_cause_output.get('priority')}). "
        f"Overall confidence: {overall_confidence:.0%}."
    )


def run_explainer(detector_output: dict, classifier_output: dict,
                   similarity_output: dict, root_cause_output: dict) -> dict:
    """Matches the Explainer Agent output contract in docs/interfaces.md."""
    breakdown = _confidence_breakdown(detector_output, classifier_output, similarity_output, root_cause_output)
    insights = _key_insights(detector_output, classifier_output, similarity_output, root_cause_output)

    api_key = os.environ.get("GROQ_API_KEY")
    summary = _fallback_summary(classifier_output, root_cause_output, breakdown["overall_confidence"])
    if api_key:
        prompt = PROMPT_TEMPLATE.format(
            defect_type=classifier_output.get("defect_type"),
            defect_confidence=classifier_output.get("defect_confidence"),
            root_cause=root_cause_output.get("root_cause"),
            root_cause_confidence=root_cause_output.get("root_cause_confidence"),
            recommended_action=root_cause_output.get("recommended_action"),
            priority=root_cause_output.get("priority"),
            overall_confidence=breakdown["overall_confidence"],
        )
        try:
            client = Groq(api_key=api_key)
            resp = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": prompt}], temperature=0.3,
            )
            summary = resp.choices[0].message.content.strip()
        except Exception:
            pass

    return {
        "confidence_breakdown": breakdown,
        "key_insights": insights,
        "report_summary": summary,
    }


if __name__ == "__main__":
    fake = dict(
        detector_output={"anomaly_detected": True, "anomaly_score": 0.89},
        classifier_output={"defect_type": "Crack", "defect_confidence": 0.9},
        similarity_output={"similar_cases": [{"similarity_score": 0.92}]},
        root_cause_output={"root_cause": "Overheating", "root_cause_confidence": 0.67,
                            "recommended_action": "Inspect heat treatment stage", "priority": "High"},
    )
    print(json.dumps(run_explainer(**fake), indent=2))
