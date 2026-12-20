"""Root Cause Agent — Owner: Member 3.

LLM-reasoning step grounded in structured evidence (never free generation):
the prompt lists only the classifier's defect call, the similarity agent's
retrieved cases + their known root causes, and any machine metadata. Falls
back to a deterministic majority-vote-style ranking over similar cases when
no GROQ_API_KEY is set, so the pipeline still runs offline during
development.

FLOW
------------------------------------------------------------------
current defect + top similar cases + historical root causes
    --> LLM reasoning (grounded, structured evidence only)
    --> ranked list of PROBABLE root causes (not a single forced guess)

Rather than committing to one root cause, this agent surfaces the top-k
candidates the evidence actually supports, each with its own confidence —
same "ranked candidates" pattern used by the Classifier Agent's
top_k_candidates and the Similarity Agent's similar_cases. This matters
because evidence is often genuinely ambiguous (e.g. similar cases disagree,
or match with middling similarity) — collapsing that into a single
over-confident answer hides the ambiguity rather than surfacing it.

Confidence calibration: rather than trusting the LLM's self-reported number
outright per candidate, each candidate's confidence is blended with how
much the retrieved similar cases agree with THAT specific candidate — an
approach carried over from prior calibration/abstention work (see
PROJECT_HANDOFF.md team context).
"""
import json
import os

from groq import Groq

MODEL = "llama-3.3-70b-versatile"

PROMPT_TEMPLATE = """You are a root-cause analyst for an industrial defect detection system.
Given the structured evidence below, infer the most likely root causes —
list multiple candidates if the evidence is ambiguous, ranked by likelihood.

Defect type: {defect_type} (confidence {defect_confidence})
Machine metadata: {metadata}

Similar historical cases (most similar first):
{similar_cases_text}

Respond with strict JSON only, no prose outside the JSON:
{{
  "probable_root_causes": [
    {{
      "root_cause": "short phrase",
      "confidence": 0.0-1.0,
      "supporting_evidence": ["point 1", "point 2"],
      "recommended_action": "short phrase",
      "priority": "Low" | "Medium" | "High"
    }}
  ]
}}
List at most 3 candidates, ordered most-to-least likely. Ground every
candidate in the evidence above — do not invent causes with no support in
the similar cases or metadata. If similar cases disagree on root cause,
reflect that by listing the competing causes as separate candidates rather
than picking one arbitrarily, and lower each candidate's confidence
accordingly. If only one cause is well-supported, return a single-item
list rather than padding it with weak guesses.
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
    """Fraction of similar cases (with a known root cause) that match this
    specific candidate — computed per-candidate, not just for a single
    top answer.
    """
    known = [c.get("known_root_cause") for c in similar_cases if c.get("known_root_cause")]
    if not known:
        return 0.5
    matches = sum(1 for k in known if k.strip().lower() == root_cause.strip().lower())
    return matches / len(known)


def _fallback_root_causes(similar_cases: list[dict], top_k: int = 3) -> list[dict]:
    """Deterministic ranking over similar cases' known root causes, used
    when no LLM API key is configured. Ranks distinct root causes by how
    many similar cases share them, so the output is still a ranked list of
    probable candidates rather than a single forced guess.
    """
    known = [c.get("known_root_cause") for c in similar_cases if c.get("known_root_cause")]
    if not known:
        return [{
            "root_cause": "Insufficient historical data to infer root cause",
            "confidence": 0.2,
            "supporting_evidence": ["No similar historical cases with a known root cause were found."],
            "recommended_action": "Escalate for manual inspection",
            "priority": "Medium",
        }]

    counts = {}
    for cause in known:
        counts[cause] = counts.get(cause, 0) + 1
    ranked_causes = sorted(counts.items(), key=lambda kv: -kv[1])[:top_k]

    candidates = []
    for cause, count in ranked_causes:
        agreement = count / len(known)
        candidates.append({
            "root_cause": cause,
            "confidence": round(0.4 + 0.5 * agreement, 3),
            "supporting_evidence": [f"{count}/{len(known)} similar cases share this root cause."],
            "recommended_action": "Inspect the flagged process stage and cross-check against the matched cases.",
            "priority": "High" if agreement > 0.6 else "Medium",
        })
    return candidates


def _calibrate_candidates(candidates: list[dict], similar_cases: list[dict]) -> list[dict]:
    """Blends each candidate's self-reported confidence with how much the
    similar cases agree with THAT specific candidate (not just the top one).
    """
    calibrated = []
    for cand in candidates:
        llm_confidence = float(cand.get("confidence", 0.5))
        agreement = _agreement_rate(similar_cases, cand.get("root_cause", ""))
        calibrated_confidence = round(0.6 * llm_confidence + 0.4 * agreement, 3)
        calibrated.append({
            "root_cause": cand.get("root_cause", "Unknown"),
            "confidence": calibrated_confidence,
            "supporting_evidence": cand.get("supporting_evidence", []),
            "recommended_action": cand.get("recommended_action", "Escalate for manual inspection"),
            "priority": cand.get("priority", "Medium"),
        })
    # re-sort by calibrated confidence — the LLM's own ordering and the
    # calibrated ordering can differ once agreement is factored in
    return sorted(calibrated, key=lambda c: -c["confidence"])


def run_root_cause(detector_output: dict, classifier_output: dict, similarity_output: dict,
                    top_k: int = 3) -> dict:
    """Matches the Root Cause Agent output contract in docs/interfaces.md.

    Output now centers on a ranked list of probable root causes rather than
    a single forced answer:

    {
      "probable_root_causes": [
        {"root_cause": ..., "confidence": ..., "supporting_evidence": [...],
         "recommended_action": ..., "priority": ...},
        ...
      ],
      # top candidate mirrored at the top level for callers that only want
      # a single answer (e.g. a dashboard summary row) without needing to
      # index into the list themselves
      "root_cause": <same as probable_root_causes[0].root_cause>,
      "root_cause_confidence": <same as probable_root_causes[0].confidence>,
    }
    """
    similar_cases = similarity_output.get("similar_cases", [])
    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        candidates = _fallback_root_causes(similar_cases, top_k=top_k)
    else:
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
            raw_candidates = parsed.get("probable_root_causes", [])
            if not raw_candidates:
                raise ValueError("LLM returned no candidates")
            candidates = _calibrate_candidates(raw_candidates[:top_k], similar_cases)
        except Exception:
            candidates = _fallback_root_causes(similar_cases, top_k=top_k)

    top = candidates[0]
    return {
        "probable_root_causes": candidates,
        "root_cause": top["root_cause"],
        "root_cause_confidence": top["confidence"],
        "supporting_evidence": top["supporting_evidence"],
        "recommended_action": top["recommended_action"],
        "priority": top["priority"],
    }


if __name__ == "__main__":
    fake_detector_output = {"raw_metadata": {"machine_id": "M-01", "component": "gear"}}
    fake_classifier_output = {"defect_type": "Crack", "defect_confidence": 0.9}
    fake_similarity_output = {
        "similar_cases": [
            {"case_id": "C-2331", "defect_type": "Gear Tooth Crack", "similarity_score": 0.92,
             "known_root_cause": "Overheating during Heat Treatment"},
            {"case_id": "C-1187", "defect_type": "Gear Tooth Crack", "similarity_score": 0.81,
             "known_root_cause": "Material fatigue from repeated load cycling"},
        ]
    }
    print(json.dumps(
        run_root_cause(fake_detector_output, fake_classifier_output, fake_similarity_output),
        indent=2,
    ))