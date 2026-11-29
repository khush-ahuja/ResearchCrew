"""Streamlit UI that shows each agent's step as it happens.

    streamlit run app.py
"""
import os

import streamlit as st

from researchcrew.config import Settings
from researchcrew.graph import build_graph
from researchcrew.llm import get_llm
from researchcrew.report import to_markdown
from researchcrew.tools import DuckDuckGoSearch, HttpFetch, TavilySearch

MAX_QUESTION_CHARS = 300
MAX_RUNS_PER_SESSION = 3  # each run makes many LLM calls; protects the shared API quota on the public demo
EXAMPLES = [
    "What are the main ways LLM agents use tools, and what are their failure modes?",
    "How does retrieval-augmented generation reduce hallucinations, and where does it still fail?",
    "What is the Model Context Protocol and why are developer tools adopting it?",
]

st.set_page_config(page_title="ResearchCrew", page_icon="🔎", layout="wide")
st.title("🔎 ResearchCrew")
st.caption("A planner, parallel researchers, a writer and a critic answer your question with cited sources. "
           "[Code, tests and evaluation on GitHub](https://github.com/khush-ahuja/ResearchCrew)")

st.session_state.setdefault("runs", 0)
st.session_state.setdefault("question", "")

st.write("Try one:")
cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES, strict=True):
    if col.button(ex, use_container_width=True):
        st.session_state.question = ex

question = st.text_input("Research question", key="question", placeholder="e.g. How do LLM agents use tools?")
max_sub = st.slider("Sub-questions", 2, 4, 3)

if st.button("Research", type="primary", disabled=not question.strip()):
    if len(question) > MAX_QUESTION_CHARS:
        st.error(f"Please keep the question under {MAX_QUESTION_CHARS} characters.")
        st.stop()
    if st.session_state.runs >= MAX_RUNS_PER_SESSION:
        st.error("This public demo allows a few research runs per visit. "
                 "Run it locally for unlimited use (see GitHub).")
        st.stop()
    st.session_state.runs += 1
    key = os.getenv("TAVILY_API_KEY")
    graph = build_graph(get_llm(Settings()), TavilySearch(key) if key else DuckDuckGoSearch(), HttpFetch(),
                        max_sub=max_sub)
    final: dict = {"question": question}
    try:
        with st.status("Agents at work...", expanded=True) as status:
            for update in graph.stream({"question": question}, stream_mode="updates"):
                for delta in update.values():
                    for t in (delta or {}).get("trace", []):
                        st.write(f"**{t['step']}** ({t['secs']}s): {t['detail']}")
                    for k, v in (delta or {}).items():
                        final[k] = final.get(k, []) + v if k in ("notes", "trace", "researched") else v
            status.update(label="Done", state="complete")
    except Exception as e:  # web search or the LLM API can rate-limit a shared demo
        st.error(f"The run stopped early ({type(e).__name__}). Web search or the model API may be "
                 "rate-limiting this shared demo; please try again in a minute.")
        st.stop()
    # the report's collapsible trace uses HTML <details>; render it with Streamlit's expander instead
    report = to_markdown(final)
    body, _, trace = report.partition("<details><summary>Agent trace</summary>")
    st.markdown(body)
    if trace:
        with st.expander("Agent trace"):
            st.markdown(trace.replace("</details>", ""))
