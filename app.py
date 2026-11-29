"""Chat-style Streamlit UI for FDA GuidanceRAG.

It looks like a chat, but every question is answered on its own: the
pipeline does not remember earlier questions. Search, reranking, answer
writing and citation checking all happen in `src/pipeline.py`; this file
only displays the results.
"""
import re

import streamlit as st

from src.config import RETRIEVAL_MODES, resolve_mode
from src.pipeline import ask

st.set_page_config(page_title="FDA GuidanceRAG", page_icon=":material/description:", layout="centered")

# Plain-English names for the four search modes shown in the sidebar.
MODE_LABELS = {
    "hybrid_rerank": "Best balance (default)",
    "hybrid_rerank_cohere": "Most accurate (needs a Cohere key)",
    "hybrid": "Faster (no reranker)",
    "vector": "Basic (meaning only)",
}

# One-click starter questions. The first two are answered and the third is
# correctly refused in our evaluation (see eval/results/).
EXAMPLES = [
    ("Major changes",
     "What type of supplement is generally required for major manufacturing changes in drug products?"),
    ("Particulates in a container",
     "What should be done if multiple visible particulates are found within a single container?"),
    ("A question it should refuse",
     "What does ICH Q7 require for equipment cleaning?"),
]

ASSISTANT_AVATAR = ":material/description:"
USER_AVATAR = ":material/person:"

st.markdown(
    """
    <style>
      .hero { text-align: center; padding: 3.5rem 0 1.5rem; }
      .hero h1 { font-size: 2rem; font-weight: 600; letter-spacing: -0.02em; margin: 0.4rem 0 0.3rem; padding: 0; }
      .hero p { color: #8A8A8A; font-size: 1.02rem; margin: 0 auto; max-width: 34rem; }
      .source-label { color: #8A8A8A; font-size: 0.85rem; margin: 0.6rem 0 0.2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def safe_markdown(text: str) -> str:
    """Stop a '$' in regulatory text from being drawn as a maths formula."""
    return text.replace("$", r"\$")


def tidy(text: str) -> str:
    """Collapse the line breaks and spaces left over from PDF extraction."""
    return safe_markdown(re.sub(r"\s+", " ", text).strip())


def run_question(question: str, mode: str) -> dict:
    """Ask the pipeline and keep only what the chat needs to redraw later."""
    answer = ask(question, mode=mode)

    latency = answer.latency_ms
    tokens = answer.usage.get("prompt_tokens", 0) + answer.usage.get("completion_tokens", 0)
    details = [answer.retrieval_config, f"search {latency.get('retrieve', 0):.0f} ms"]
    if latency.get("rerank"):
        details.append(f"rerank {latency['rerank']:.0f} ms")
    details.append(f"write {latency.get('generate', 0) / 1000:.1f} s")
    details.append(f"{tokens:,} tokens")
    if answer.retrieval_score is not None:
        details.append(f"top score {answer.retrieval_score:+.2f}")

    sources = [] if answer.abstained else [
        {"source": c.source, "page": c.page, "section": c.section, "text": c.text, "url": c.url}
        for c in answer.contexts
    ]
    return {
        "role": "assistant",
        "content": answer.text,
        "abstained": answer.abstained,
        "sources": sources,
        "details": " · ".join(details),
    }


def show_assistant(msg: dict) -> None:
    """Draw one assistant reply: the answer (or refusal), its sources, its details."""
    if msg["abstained"]:
        with st.container(border=True):
            st.markdown("**Not in the documents, so it won't guess**")
            st.caption(msg["content"])
    else:
        st.markdown(safe_markdown(msg["content"]))
        st.markdown('<div class="source-label">Sources</div>', unsafe_allow_html=True)
        for i, src in enumerate(msg["sources"], 1):
            title = f"[{i}]  {src['source']} · page {src['page']}"
            if src["section"] and src["section"] != "Unknown Section":
                title += f" · {src['section']}"
            with st.expander(title):
                st.markdown(tidy(src["text"]))
                st.markdown(f"[Open the FDA page]({src['url']})")
    st.caption(msg["details"])


# ---- Conversation state ---------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "queued" not in st.session_state:
    st.session_state.queued = None  # a starter question clicked on the welcome screen

# ---- Sidebar --------------------------------------------------------------
with st.sidebar:
    st.markdown("### FDA GuidanceRAG")
    if st.button("New chat", icon=":material/add:", width="stretch"):
        st.session_state.messages = []
        st.session_state.queued = None
        st.rerun()

    st.divider()
    mode = st.radio(
        "Search mode",
        RETRIEVAL_MODES,
        index=RETRIEVAL_MODES.index(resolve_mode()),
        format_func=lambda m: MODE_LABELS.get(m, m),
        help="All four search the same 84 documents. The reranker reads the top 50 "
             "results closely and keeps the best 5.",
    )
    st.caption(f"Technical name: {mode}")

    st.divider()
    st.caption(
        "Answers come only from 84 FDA CMC guidance documents, and every sentence "
        "cites its source. Each question is answered on its own: the app doesn't "
        "remember earlier questions."
    )

# ---- Welcome screen (empty chat) ------------------------------------------
if not st.session_state.messages and st.session_state.queued is None:
    st.markdown(
        """
        <div class="hero">
          <h1>FDA GuidanceRAG</h1>
          <p>Ask about FDA drug-manufacturing (CMC) guidance. Every answer cites
          its sources, or says it doesn't know.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for col, (label, question) in zip(st.columns(3), EXAMPLES):
        with col, st.container(border=True):
            st.markdown(f"**{label}**")
            st.caption(question)
            if st.button("Ask this", key=f"example-{label}", width="stretch"):
                st.session_state.queued = question
                st.rerun()

# ---- Chat history -----------------------------------------------------------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(safe_markdown(msg["content"]))
    else:
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            show_assistant(msg)

# ---- New question -----------------------------------------------------------
typed = st.chat_input("Ask about FDA CMC guidance…")
question = typed or st.session_state.queued
st.session_state.queued = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(safe_markdown(question))
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        try:
            with st.spinner("Searching 84 FDA documents…"):
                reply = run_question(question, mode)
        except Exception as err:  # e.g. a missing API key; show it instead of a stack trace
            st.error(f"Something went wrong: {err}")
        else:
            show_assistant(reply)
            st.session_state.messages.append(reply)
