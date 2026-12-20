"""UI / Report — Owner: Member 2.

Streamlit front end that uploads an image, runs the full agent pipeline
(orchestrator/graph.py), and renders the merged report per docs/interfaces.md
section 6: image + heatmap, defect + confidence, similar cases, root cause +
action, confidence breakdown chart, downloadable JSON.
"""
import json
import os
import sys
import tempfile

import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from orchestrator.graph import run_pipeline  # noqa: E402

st.set_page_config(page_title="Industrial Anomaly Investigator", layout="wide")
st.title("Industrial Anomaly Investigator")

with st.sidebar:
    st.header("Machine metadata (optional)")
    machine_id = st.text_input("Machine ID")
    component = st.text_input("Component")
    process_stage = st.text_input("Process stage")
    batch_id = st.text_input("Batch ID")

uploaded = st.file_uploader("Upload a component image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1]) as tmp:
        tmp.write(uploaded.read())
        image_path = tmp.name

    metadata = {
        "machine_id": machine_id or None,
        "component": component or None,
        "process_stage": process_stage or None,
        "batch_id": batch_id or None,
    }

    if st.button("Run analysis", type="primary"):
        with st.spinner("Running detector -> classifier -> similarity -> root cause -> explainer..."):
            result = run_pipeline(image_path, metadata)

        detector, classifier = result["detector"], result["classifier"]
        similarity, root_cause, explainer = result["similarity"], result["root_cause"], result["explainer"]

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Uploaded image")
            st.image(image_path, use_container_width=True)
        with col2:
            st.subheader("Anomaly heatmap")
            if detector.get("heatmap_path"):
                st.image(detector["heatmap_path"], use_container_width=True)
            else:
                st.info("No anomaly detected — no heatmap generated.")

        st.subheader("Defect classification")
        st.metric(classifier["defect_type"], f"{classifier['defect_confidence']:.0%} confidence")
        st.table(classifier["top_k_candidates"])

        st.subheader("Similar historical cases")
        if similarity["similar_cases"]:
            st.table(similarity["similar_cases"])
        else:
            st.info("No similar cases found.")

        st.subheader("Root cause analysis")
        st.write(f"**{root_cause['root_cause']}** — {root_cause['root_cause_confidence']:.0%} confidence, "
                  f"priority **{root_cause['priority']}**")
        st.write(f"Recommended action: {root_cause['recommended_action']}")
        st.write("Supporting evidence:")
        for point in root_cause["supporting_evidence"]:
            st.write(f"- {point}")

        st.subheader("Confidence breakdown")
        st.bar_chart(explainer["confidence_breakdown"])

        st.subheader("Report summary")
        st.write(explainer["report_summary"])
        for insight in explainer["key_insights"]:
            st.write(f"- {insight}")

        st.download_button(
            "Download full report (JSON)",
            data=json.dumps(result, indent=2),
            file_name="anomaly_report.json",
            mime="application/json",
        )
