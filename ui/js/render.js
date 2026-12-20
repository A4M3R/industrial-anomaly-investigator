// Pure DOM rendering, no framework. Swap DASHBOARD_DATA (data.js) for a
// fetch() response and call renderDashboard(data) again to refresh.

function pct(v) {
  return `${Math.round(v * 100)}%`;
}

function confidenceColor(v) {
  if (v >= 0.85) return "var(--good)";
  if (v >= 0.6) return "var(--warn)";
  return "var(--bad)";
}

function renderMeta(data) {
  const metaBlock = document.getElementById("meta-block");
  metaBlock.innerHTML = `
    <span>Batch: <strong>${data.input.metadata["Batch ID"]}</strong></span>
    <span>Machine: <strong>${data.input.metadata["Machine ID"]}</strong></span>
    <span>${data.input.metadata["Timestamp"]}</span>
  `;
}

function renderImageCard(data) {
  document.getElementById("input-image").src = data.input.imageUrl;

  const crop = document.getElementById("defect-crop");
  const c = data.input.crop;
  crop.style.top = c.top;
  crop.style.left = c.left;
  crop.style.width = c.width;
  crop.style.height = c.height;

  const metaTable = document.getElementById("metadata-table");
  metaTable.innerHTML = Object.entries(data.input.metadata)
    .map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`)
    .join("");
}

function renderPipeline(data) {
  const list = document.getElementById("pipeline-list");
  list.innerHTML = data.pipeline
    .map(
      (step) => `
      <li>
        <div class="step-title">${step.title}</div>
        <div class="step-desc">${step.desc}</div>
        ${step.output ? `<span class="step-output">${step.output}</span>` : ""}
      </li>
    `
    )
    .join("");
}

function renderResults(data) {
  const r = data.results;

  document.getElementById("heatmap-image").src = data.input.heatmapUrl;

  document.getElementById("defect-name").textContent = r.defectType.name;
  document.getElementById("defect-confidence").textContent =
    `Confidence: ${pct(r.defectType.confidence)}`;

  document.getElementById("score-value").textContent = r.anomalyScore.toFixed(2);
  const scoreFill = document.getElementById("score-bar-fill");
  scoreFill.style.width = pct(r.anomalyScore);
  scoreFill.style.background = confidenceColor(r.anomalyScore);

  document.getElementById("root-cause-title").textContent = r.rootCause.title;
  document.getElementById("root-cause-confidence").textContent =
    `Confidence: ${pct(r.rootCause.confidence)}`;

  document.getElementById("action-text").textContent = r.recommendedAction.text;
  document.getElementById("action-priority").textContent =
    `Priority: ${r.recommendedAction.priority}`;

  document.getElementById("insights-list").innerHTML = r.keyInsights
    .map((i) => `<li>${i}</li>`)
    .join("");

  document.getElementById("confidence-list").innerHTML = r.confidenceBreakdown
    .map(
      (c) => `
      <div class="confidence-item">
        <span>${c.label}</span>
        <span>${c.value.toFixed(2)}</span>
        <div class="confidence-item__bar">
          <div class="confidence-item__fill" style="width:${pct(c.value)}; background:${confidenceColor(c.value)};"></div>
        </div>
      </div>
    `
    )
    .join("");

  document.getElementById("summary-text").textContent = r.summary.text;
  document.getElementById("summary-overall").textContent = pct(r.summary.overallConfidence);
}

function renderDashboard(data) {
  renderMeta(data);
  renderImageCard(data);
  renderPipeline(data);
  renderResults(data);
}

document.addEventListener("DOMContentLoaded", () => {
  renderDashboard(DASHBOARD_DATA);
});