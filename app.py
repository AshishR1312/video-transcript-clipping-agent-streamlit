"""
Streamlit UI for Video Transcript Clipping Agent.
LEC AI AI Engineering Intern Assessment.
"""

import json
import os
import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from agent import TranscriptClippingAgent
from utils import load_transcript, format_timestamp



st.set_page_config(
    page_title="Transcript Clipping Agent",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Video Transcript Clipping Agent")
st.caption("AI Agent for precise transcript boundary clipping and auditable candidate evaluation using Gemini Function Calling.")

# Sidebar: Transcript Selection
st.sidebar.header("📁 1. Select Transcript")
dataset_option = st.sidebar.radio(
    "Choose a dataset:",
    [
        "Demo 1: Multiple Matches (Pricing Model)",
        "Demo 2: Ambiguous Speakers & No Punctuation (Onboarding)",
        "Upload Custom JSON"
    ]
)

transcript_data = None

if dataset_option == "Demo 1: Multiple Matches (Pricing Model)":
    transcript_path = "data/demo_multiple_matches.json"
    if os.path.exists(transcript_path):
        transcript_data = load_transcript(transcript_path)
        default_query = "Find the part where they explain the pricing model."
elif dataset_option == "Demo 2: Ambiguous Speakers & No Punctuation (Onboarding)":
    transcript_path = "data/demo_ambiguous_speakers.json"
    if os.path.exists(transcript_path):
        transcript_data = load_transcript(transcript_path)
        default_query = "Find where they explain how user onboarding and workspace setup works."
else:
    uploaded_file = st.sidebar.file_uploader("Upload Transcript JSON", type=["json"])
    default_query = "Find the main topic explanation."
    if uploaded_file:
        try:
            transcript_data = json.load(uploaded_file)
        except Exception as e:
            st.sidebar.error(f"Error loading file: {e}")

if transcript_data:
    st.sidebar.info(f"Loaded: **{len(transcript_data.get('words', []))} words**")
    with st.sidebar.expander("View Raw Transcript Snippet"):
        words = transcript_data.get("words", [])
        st.text(" ".join(w["word"] for w in words[:60]) + "...")

# Main Request Input
st.subheader("💬 2. Natural Language Request")
user_query = st.text_input(
    "Enter what part you want the agent to locate in the transcript:",
    value=default_query if "default_query" in locals() else ""
)

col_run, col_info = st.columns([1, 4])
with col_run:
    run_btn = st.button("🚀 Run Agent", type="primary", use_container_width=True)

if run_btn:
    if not transcript_data:
        st.error("Please select or upload a valid transcript first.")
    elif not user_query.strip():
        st.warning("Please enter a query.")
    else:
        with st.spinner("Agent running tools: `search_transcript` ➔ `rank_candidates` ➔ `resolve_boundaries`..."):
            agent = TranscriptClippingAgent()
            result = agent.run(user_query, transcript_data)

        if result.get("success"):
            explanation = result["auditable_explanation"]
            boundary = result["boundary_result"]

            # Top summary box
            st.success(f"🎯 **Found Match**: {boundary['candidate_id']} | Start: {boundary['start_timestamp']}s (Word {boundary['final_start_word']}) ➔ End: {boundary['end_timestamp']}s (Word {boundary['final_end_word']})")

            st.markdown("---")

            # Two Column layout: Left = Final Clip, Right = Auditable Explanation
            c_left, c_right = st.columns([3, 2])

            with c_left:
                st.subheader("✂️ Final Selected Clip")
                st.markdown(f"**Timestamps:** `{format_timestamp(boundary['start_timestamp'])}` ({boundary['start_timestamp']}s) to `{format_timestamp(boundary['end_timestamp'])}` ({boundary['end_timestamp']}s)")
                st.markdown(f"**Word Range:** Index `{boundary['final_start_word']}` to `{boundary['final_end_word']}` ({boundary['word_count']} words)")
                
                st.info(f"\"{boundary['selected_text']}\"")

                st.subheader("🔍 Boundary Decisions")
                st.markdown(f"**Start Boundary (Word {boundary['final_start_word']}):** {boundary['start_boundary_reason']}")
                st.markdown(f"**End Boundary (Word {boundary['final_end_word']}):** {boundary['end_boundary_reason']}")

            with c_right:
                st.subheader("⚖️ Candidates Considered")
                for cand in explanation["candidates_considered"]:
                    is_winner = cand["candidate_id"] == result["selected_candidate_id"]
                    card_title = f"{'🏆 ' if is_winner else '❌ '}{cand['candidate_id']} (Score: {cand['score']}/100)"
                    with st.expander(card_title, expanded=is_winner):
                        # Support both possible key names coming from JS/py server responses
                        word_range = cand.get("word_range") or cand.get("candidate_range") or "Words N/A"
                        timestamp_range = cand.get("timestamp_range") or cand.get("timestamp_range") or "Timestamps N/A"
                        st.caption(f"{word_range} | {timestamp_range}")
                        st.markdown(f"**Reason:** {cand.get('reason', '')}")
                        st.text(f"\"{cand.get('snippet', '')}\"")

            st.markdown("---")
            st.subheader("📋 Auditable Assessment Report")
            
            report_md = f"""
### 1. Request
"{explanation['request']}"

### 2. Candidates Considered
"""
            for c in explanation['candidates_considered']:
                word_range = c.get('word_range') or c.get('candidate_range') or 'Words N/A'
                timestamp_range = c.get('timestamp_range') or c.get('timestamp_range') or 'Timestamps N/A'
                reason = c.get('reason', '')
                report_md += f"- **{c['candidate_id']}** ({word_range}, {timestamp_range}) — Score: `{c['score']}/100`\n  - *Reason:* {reason}\n"

            report_md += f"""
### 3. Selected Candidate
- **{explanation['selected_candidate']['candidate_id']}** (Score: `{explanation['selected_candidate']['score']}/100`)
- *Justification:* {explanation['selected_candidate']['justification']}

### 4. Boundary Resolutions
- **Start Boundary:** Word `{explanation['start_boundary']['word_index']}` ({explanation['start_boundary']['timestamp']}s)
  - *Evidence:* {explanation['start_boundary']['reason']}
- **End Boundary:** Word `{explanation['end_boundary']['word_index']}` ({explanation['end_boundary']['timestamp']}s)
  - *Evidence:* {explanation['end_boundary']['reason']}

### 5. Ambiguity & Edge Case Analysis
{explanation['ambiguity_analysis']}
"""
            st.markdown(report_md)
            st.download_button(
                "📥 Download Auditable Report (.txt)",
                data=report_md,
                file_name="transcript_clipping_report.md",
                mime="text/markdown"
            )

        else:
            st.error(result.get("error", "An error occurred during agent execution."))
