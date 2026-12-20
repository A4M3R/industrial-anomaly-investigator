// Replace this object with a fetch() call to your backend once the
// detection + root-cause agents are wired up. Shape is what render.js expects.

const DASHBOARD_DATA = {
  input: {
    imageUrl: "https://via.placeholder.com/500x500.png?text=Input+Image",
    heatmapUrl: "https://via.placeholder.com/500x500.png?text=Anomaly+Heatmap",
    crop: { top: "55%", left: "45%", width: "25%", height: "25%" },
    metadata: {
      "Machine ID": "MCH-IND-45",
      "Component": "Gear Shaft",
      "Process Stage": "Heat Treatment",
      "Batch ID": "BT-7781",
      "Timestamp": "24 May 2024, 10:35 AM",
      "Environment": "Temp 42°C, Humidity 63%"
    }
  },

  pipeline: [
    { title: "1. Anomaly Detection Agent", desc: "Detects anomalous regions using deep learning.", output: null },
    { title: "2. Defect Classification Agent", desc: "Classifies the defect type (CNN + ViT model).", output: "Predicted Defect: Gear Tooth Crack (Conf: 93.4%)" },
    { title: "3. Similarity & Retrieval Agent", desc: "Finds similar historical cases from vector database.", output: "Top Match: Case ID C-2331 (Similarity 92%)" },
    { title: "4. Root Cause Analysis Agent", desc: "Infers probable root causes from patterns + metadata.", output: "Top Root Cause: Overheating during Heat Treatment (Conf: 67%)" },
    { title: "5. Recommendation Agent", desc: "Suggests corrective actions & preventive measures.", output: "Recommended Action: Inspect & replace affected gears" },
    { title: "6. Report Generation Agent", desc: "Generates structured report with key insights.", output: "Report Generated" }
  ],

  results: {
    defectType: { name: "Gear Tooth Crack", confidence: 0.934 },
    anomalyScore: 0.89,
    rootCause: { title: "Overheating during Heat Treatment", confidence: 0.67 },
    recommendedAction: { text: "Inspect & replace affected gears in batch BT-7781", priority: "High" },
    keyInsights: [
      "High intensity anomaly detected on gear tooth region.",
      "Similar pattern found in 92% matching historical case.",
      "Heat treatment temperature deviation is the most probable root cause."
    ],
    confidenceBreakdown: [
      { label: "Anomaly Detection", value: 0.93 },
      { label: "Defect Classification", value: 0.93 },
      { label: "Similarity Matching", value: 0.92 },
      { label: "Root Cause Analysis", value: 0.67 },
      { label: "Overall Confidence", value: 0.91 }
    ],
    summary: {
      text: "Anomaly detected with high confidence. Root cause identified based on historical patterns and process metadata. Corrective action recommended to prevent recurrence.",
      overallConfidence: 0.91
    }
  }
};