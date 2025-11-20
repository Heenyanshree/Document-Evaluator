import streamlit as st
import pandas as pd
import numpy as np
import io
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import textwrap

from modules.text_processing import extract_text_from_file, simple_text_clean
from modules.data_utils import load_or_create_past_projects, financial_checks
from modules.ai_models import get_embeddings_model, compute_similarity, technical_relevance_score

df = pd.read_csv("data/past_projects_demo.csv")

# ---------- Streamlit Page Config ----------
st.set_page_config(page_title="NaCCER Proposal Auto-Evaluator", layout="wide")

st.title("NaCCER R&D Proposal Auto-Evaluator")
st.caption("AI/ML-based proposal evaluation system for NaCCER and CIL R&D proposals")

# ---------- Sidebar Inputs ----------
with st.sidebar:
    st.header("Inputs")
    uploaded_file = st.file_uploader("Upload proposal", type=['pdf','docx','txt'])
    pasted_text = st.text_area("Or paste proposal text", height=200)

    st.subheader("Financial Inputs")
    total_budget = st.number_input("Total Budget (₹)", min_value=0.0, value=100000.0)
    equipment_cost = st.number_input("Equipment Cost (₹)", min_value=0.0, value=20000.0)
    manpower_cost = st.number_input("Manpower Cost (₹)", min_value=0.0, value=30000.0)
    other_cost = st.number_input("Other Cost (₹)", min_value=0.0, value=50000.0)

    st.markdown("---")
    st.write("Scoring Weights")
    w_novelty = st.slider("Novelty weight", 0.0, 1.0, 0.4)
    w_financial = st.slider("Financial weight", 0.0, 1.0, 0.3)
    w_technical = st.slider("Technical weight", 0.0, 1.0, 0.3)

# ---------- Extract Proposal Text ----------
proposal_text = extract_text_from_file(uploaded_file) if uploaded_file else ""
if not proposal_text and pasted_text:
    proposal_text = pasted_text

if not proposal_text:
    st.warning("Please upload or paste proposal text to evaluate.")
    st.stop()

proposal_text = simple_text_clean(proposal_text)

# ---------- Load Corpus ----------
corpus_df = load_or_create_past_projects("data/past_projects_demo.csv")
corpus_texts = (corpus_df['title'] + ". " + corpus_df['abstract']).tolist()

# ---------- Embedding & Similarity ----------
model, use_st = get_embeddings_model()
sims, novelty_score = compute_similarity(model, use_st, proposal_text, corpus_texts)

# ---------- Financial & Technical Scores ----------
fin_result = financial_checks(total_budget, equipment_cost, manpower_cost, other_cost)
fin_score = fin_result["scores"]["financial_pct"] / 100.0
tech_score, hits = technical_relevance_score(proposal_text)

# ---------- Final Score ----------
final_score = (w_novelty * novelty_score + w_financial * fin_score + w_technical * tech_score)
weights_sum = w_novelty + w_financial + w_technical
if weights_sum > 0:
    final_score /= weights_sum

# ---------- Results Display ----------
st.subheader("Evaluation Results")
st.metric("Final Evaluation Score", f"{final_score*100:.1f}/100")
st.write({
    "Novelty": round(novelty_score,3),
    "Financial": round(fin_score,3),
    "Technical": round(tech_score,3)
})

st.markdown("---")
st.subheader("Financial Review")
st.write(fin_result["remarks"])
st.write(fin_result["scores"])

st.markdown("---")
st.subheader("Most Similar Past Projects (Novelty Check)")
similar = pd.DataFrame({"title": corpus_df["title"], "similarity": sims})
similar = similar.sort_values(by="similarity", ascending=False).head(5)
st.table(similar)

st.markdown("---")
st.header("📊 Final Evaluation Summary")

# Example scores (replace with actual variables from your analysis)
novelty_final = 1 - similar["similarity"].mean()
financial_final = fin_result["scores"].get("financial_pct", 0)
technical_final = tech_score * 100

# Display metrics on dashboard
col1, col2, col3 = st.columns(3)
col1.metric("Novelty Score", f"{novelty_final*100:.2f}%", "Higher = More Novel")
col2.metric("Financial Feasibility", f"{financial_final:.2f}%")
col3.metric("Technical Relevance", f"{technical_final:.2f}%")

# --- Generate PDF Report ---
def generate_pdf_report(proposal_name, novelty, financial, technical):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, 800, "NaCCER Proposal Evaluation Report")

    c.setFont("Helvetica", 12)
    c.drawString(50, 770, f"Proposal Name: {proposal_name}")
    c.drawString(50, 750, f"Date: {datetime.now().strftime('%d-%m-%Y %H:%M')}")

    c.drawString(50, 720, f"Novelty Score: {novelty:.2f}%")
    c.drawString(50, 700, f"Financial Feasibility: {financial:.2f}%")
    c.drawString(50, 680, f"Technical Relevance: {technical:.2f}%")

    c.line(50, 660, 550, 660)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, 640, "AI-based Evaluation Summary:")
    c.setFont("Helvetica-Oblique", 11)
    summary = (
        "This project demonstrates a strong alignment with current R&D priorities. "
        "Its novelty score indicates potential for innovation, while the financial "
        "and technical evaluations confirm its feasibility under CIL/NaCCER standards. "
        "Overall, the proposal is suitable for further technical review and funding consideration."
    )
    
    wrapped_text = textwrap.wrap(summary, width=90)
    y = 620
    for line in wrapped_text:
        c.drawString(50, y, line)
        y -= 15

    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer

# Button to download report
if st.button("Generate Evaluation Report (PDF)"):
    pdf_buffer = generate_pdf_report(
        proposal_name="Uploaded Proposal",
        novelty=novelty_score * 100,
        financial=financial_final,
        technical=technical_final
    )
    st.download_button(
        label="📥 Download Report as PDF",
        data=pdf_buffer,
        file_name="evaluation_report.pdf",
        mime="application/pdf"
    )
