"""Streamlit evaluator: quick grounding and retrieval sanity checks."""

import os
import sys

import streamlit as st  # type: ignore

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.settings import Settings
from rag_engine.qa import answer_question

st.set_page_config(page_title="FinSightAI Evaluator", layout="wide")
settings = Settings()

st.title("Evaluation Dashboard (stub)")
st.caption("Quick checks for grounding and context size")

ticker = st.text_input("Ticker", value="AAPL").upper().strip()
question = st.text_input("Question", value="Summarize risk factors this quarter")
persona = st.selectbox("Persona", ["cfa", "retail", "skeptic"], index=0)
run = st.button("Run evaluation")

if run and ticker:
    with st.spinner("Evaluating..."):
        result = answer_question(
            settings, vector_subdir=ticker, question=question, persona=persona, top_k=6
        )
    answer = result.get("answer", "")
    ctx = result.get("context", [])
    grounding = any(f"[{i}]" in answer for i in range(1, len(ctx) + 1))
    st.metric("Retrieved Chunks", len(ctx))
    st.metric("Has Citations in Answer", "Yes" if grounding else "No")
    st.text_area("Answer", value=answer, height=240)
