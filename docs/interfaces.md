# Agent Interfaces — Industrial Anomaly Investigator (PS2)

All agents communicate via JSON. Each agent takes a well-defined input and
returns a well-defined output so the pipeline can be built in parallel and
integrated without surprises.

Pipeline order:
Detector -> Classifier -> Similarity -> Root Cause -> Explainer -> Report (UI)

---

## 1. Detector Agent (`agents/detector`)
**Owner:** Lekha

### Input
```json
{
  "image_path": "string (path to uploaded image)",
  "metadata": {
    "machine_id": "string | null",
    "component": "string | null",
    "process_stage": "string | null",
    "batch_id": "string | null",
    "timestamp": "ISO8601 string | null"
  }
}
```

### Output
```json
{
  "anomaly_detected": true,
  "anomaly_score": 0.89,
  "heatmap_path": "string (path to saved heatmap image/overlay)",
  "bbox": {"x": 120, "y": 80, "w": 60, "h": 40},
  "raw_metadata": { "...same metadata passed through..." }
}
```

Notes:
- `anomaly_score` normalized 0–1.
- If no anomaly detected, `bbox` and `heatmap_path` can be null.
- Model choice (autoencoder / PatchCore / fine-tuned CNN) is an implementation
  detail — output shape must not change regardless of model chosen.

---

## 2. Classifier Agent (`agents/classifier`)
**Owner:** ⚠️ unassigned — needs owner

### Input
Takes full Detector Agent output as-is.

### Output
```json
{
  "defect_type": "string (e.g. 'Gear Tooth Crack')",
  "defect_confidence": 0.934,
  "top_k_candidates": [
    {"label": "Gear Tooth Crack", "confidence": 0.934},
    {"label": "Surface Scratch", "confidence": 0.041}
  ]
}
```

---

## 3. Similarity / Retrieval Agent (`agents/similarity`)
**Owner:** Member 4

### Input
Takes Detector + Classifier output combined.

### Output
```json
{
  "similar_cases": [
    {
      "case_id": "C-2331",
      "similarity_score": 0.92,
      "defect_type": "Gear Tooth Crack",
      "image_path": "string",
      "known_root_cause": "string | null"
    }
  ]
}
```

Notes:
- Backed by FAISS index over a small seeded case DB (can be synthetic for demo).
- Return top-3 matches by default, configurable via `top_k` param.

---

## 4. Root Cause Agent (`agents/root_cause`)
**Owner:** Member 3

### Input
Takes Detector + Classifier + Similarity output combined.

### Output
```json
{
  "root_cause": "string (e.g. 'Overheating during Heat Treatment')",
  "root_cause_confidence": 0.67,
  "supporting_evidence": [
    "string reasoning point 1",
    "string reasoning point 2"
  ],
  "recommended_action": "string",
  "priority": "Low | Medium | High"
}
```

Notes:
- This is an LLM-reasoning step over structured evidence — ground it in the
  similarity matches + metadata, not free generation.
- `root_cause_confidence` should follow a calibration approach (don't just ask
  the LLM to output a number — validate against known cases where possible).

---

## 5. Explainer Agent (`agents/explainer`)
**Owner:** ⚠️ unassigned — needs owner

### Input
Takes full upstream output (Detector + Classifier + Similarity + Root Cause).

### Output
```json
{
  "confidence_breakdown": {
    "anomaly_detection": 0.93,
    "defect_classification": 0.93,
    "similarity_matching": 0.92,
    "root_cause_analysis": 0.67,
    "overall_confidence": 0.91
  },
  "key_insights": [
    "string insight 1",
    "string insight 2"
  ],
  "report_summary": "string (2-3 sentence human-readable summary)"
}
```

---

## 6. UI / Report (`ui/app.py`)
**Owner:** Member 2

Consumes the full merged JSON object (all agent outputs combined under one
dict keyed by agent name) and renders:
- Uploaded image + heatmap overlay
- Defect type + confidence
- Similar historical cases (thumbnails)
- Root cause + recommended action
- Confidence breakdown chart
- Downloadable report (PDF or JSON)

---

## Orchestration

Suggested: LangGraph state machine where each node calls one agent function
and appends its output to a shared state dict. State dict keys:
`detector`, `classifier`, `similarity`, `root_cause`, `explainer`.

```json
{
  "detector": { ... },
  "classifier": { ... },
  "similarity": { ... },
  "root_cause": { ... },
  "explainer": { ... }
}
```

## Open items for team sync
- [ ] Assign owner for Classifier Agent
- [ ] Assign owner for Explainer Agent
- [ ] Confirm dataset (MVTec AD recommended for fastest working demo)
- [ ] Confirm LLM/API choice for root_cause + explainer agents
