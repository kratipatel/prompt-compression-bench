import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import streamlit as st
import yaml
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv(os.path.join(ROOT, ".env"))

from src.compress.compressor import compress, ratio_to_rate, count_tokens
from src.llm.client import call_llm

with open(os.path.join(ROOT, "configs", "experiment.yaml"), encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

MAX_CHARS = 100000


def estimate_cost(in_tokens, out_tokens):
    p_in = CFG.get("price_per_1m_input_usd", 0.0) or 0.0
    p_out = CFG.get("price_per_1m_output_usd", 0.0) or 0.0
    return in_tokens * p_in / 1e6 + out_tokens * p_out / 1e6


def read_prompt(name):
    with open(os.path.join(ROOT, "prompts", name), encoding="utf-8") as f:
        return f.read()


st.set_page_config(page_title="Prompt Compression Middleware")
st.title("Prompt Compression Middleware")
st.caption("Compress a long document with LLMLingua-2, then ask an LLM about it.")

file = st.file_uploader("Upload a PDF or log file", type=["pdf", "txt", "log"])
ratio = st.selectbox("Compression ratio (1 = no compression)", [1, 2, 3, 5])
task = st.radio("Task", ["Question answering", "Summarization"])
question = ""
if task == "Question answering":
    question = st.text_input("Question")

if file and st.button("Run"):
    if file.name.lower().endswith(".pdf"):
        text = "\n".join(p.extract_text() or "" for p in PdfReader(file).pages)
    else:
        text = file.read().decode("utf-8", errors="ignore")

    if not text.strip():
        st.error("No text could be read from this file.")
        st.stop()
    if len(text) > MAX_CHARS:
        st.warning(f"File is long, using the first {MAX_CHARS} characters only.")
        text = text[:MAX_CHARS]
    if task == "Question answering" and not question.strip():
        st.error("Please type a question.")
        st.stop()

    with st.spinner("Compressing (the first run loads the model, so it can take a while)..."):
        comp = compress(text, ratio_to_rate(ratio))

    template = read_prompt("qa.txt" if task == "Question answering" else "summarize.txt")
    prompt = template.format(context=comp["text"], question=question)

    with st.spinner("Calling the LLM..."):
        out = call_llm(prompt)

    orig = comp["orig_tokens"]
    kept = comp["comp_tokens"]
    saved = 1 - kept / max(1, orig)

    c1, c2, c3 = st.columns(3)
    c1.metric("Original tokens", orig)
    c2.metric("Compressed tokens", kept)
    c3.metric("Tokens saved", f"{saved:.0%}")

    cost = estimate_cost(out.get("in_tokens", 0), out.get("out_tokens", 0))
    st.write(
        f"Compression time: {comp.get('time_s', 0.0):.1f}s | "
        f"LLM time: {out.get('time_s', 0.0):.1f}s | "
        f"Estimated cost: ${cost:.4f}"
    )

    st.subheader("Answer")
    st.write(out["answer"])
    with st.expander("Compressed text"):
        st.write(comp["text"])