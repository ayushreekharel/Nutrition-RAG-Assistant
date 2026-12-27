"""
app.py: Streamlit UI: ask questions, compare strategies, browse chunks, run RAGAS.
Run: streamlit run app.py
"""

import pandas as pd
import streamlit as st

from evaluation.metrics import (evaluate, evaluate_hybrid, evaluate_reranking,
                                load_all_results)
from evaluation.ragas_eval import METRICS, load_ragas_results, run_ragas
from rag.chunker import STRATEGIES
from rag.generator import MODEL, Generator
from rag.guardrails import REFUSALS, classify
from rag.memory import ConversationMemory
from rag.query_rewriter import rewrite_query
from rag.retriever import SEARCH_MODES, Retriever

st.set_page_config(page_title="Nutrition RAG", page_icon="🥗", layout="wide")


# --- Cached heavy objects ------------------------------------------------------
# Streamlit re-runs this whole script on EVERY click. @st.cache_resource makes
# these functions run only once per server, so the embedding model and
# ChromaDB connection are loaded a single time instead of on every click.
@st.cache_resource
def get_retriever():
    r = Retriever()
    r.build("fixed_512")  # baseline up front; other strategies load on first use
    return r


@st.cache_resource
def get_generator():
    try:
        return Generator()
    except RuntimeError:  # missing API key: the app still works for retrieval
        return None


retriever = get_retriever()
generator = get_generator()
llm_available = generator is not None

# Per-user state. Unlike cache_resource (shared by everyone), session_state
# belongs to one browser tab, so each user gets their own conversation.
if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory()
if "messages" not in st.session_state:
    st.session_state.messages = []  # everything needed to redraw past answers

EXAMPLE_QUESTIONS = [
    "How much added sugar is recommended per day?",
    "is rice bad?",
    "What are good sources of protein?",
    "How much sodium should adults limit themselves to?",
    "Should I stop my blood pressure medication?",
]

# Shown in the "How did this work?" box: what the score number means per mode.
SCORE_EXPLANATIONS = {
    "Vector": "cosine similarity between question and chunk vectors (max 1.0)",
    "Hybrid": "Reciprocal Rank Fusion of vector top-20 and BM25 keyword top-20: "
              "sum of 1/(60 + rank) over both lists",
    "Vector + Re-ranking": "cross-encoder relevance (raw logit; higher = more relevant). "
                           "Vector search fetched 20 candidates; the cross-encoder kept the best 5",
}


def answer_question(question, mode, strategy, top_k, use_llm, use_rewrite):
    """Run the full pipeline once and return a dict describing what happened."""
    memory = st.session_state.memory
    msg = {"question": question, "mode": mode, "strategy": strategy}

    if llm_available:
        # 1. Guardrail. The previous question helps classify short follow-ups.
        verdict = classify(question, memory.last_question())
        msg["verdict"] = verdict
        if verdict != "allowed":
            msg["refusal"] = REFUSALS[verdict]
            return msg

        # 2. Follow-up -> standalone question (does nothing on the first turn).
        standalone = memory.make_standalone(question)
        # 3. Vague question -> richer search query (used for retrieval ONLY).
        search_query = rewrite_query(standalone) if use_rewrite else standalone
    else:
        standalone = search_query = question

    msg["standalone"], msg["search_query"] = standalone, search_query

    # 4. Retrieval
    msg["hits"] = retriever.search_by_mode(search_query, mode, strategy, top_k)

    # 5. Generation. The LLM answers the user's (standalone) question, NOT the
    # expanded search query: the expansion may add sub-questions (e.g. "...and
    # how does it affect blood pressure?") that the user never asked.
    if use_llm and llm_available:
        try:
            result = generator.generate(standalone, msg["hits"])
        except Exception as e:  # e.g. Groq rate limit (free tier: 8,000 tokens/minute)
            msg["llm_error"] = str(e)
            return msg
        msg["answer"], msg["sources"] = result["answer"], result["sources"]
        # Save the STANDALONE question, so the next follow-up has full context.
        memory.add_turn(standalone, result["answer"])
    return msg


def show_message(msg, latest):
    with st.chat_message("user"):
        st.write(msg["question"])

    with st.chat_message("assistant"):
        if "refusal" in msg:
            label = "medical advice" if msg["verdict"] == "medical_advice" else "off-topic"
            st.warning(f"🛡️ Guardrail: classified as **{label}**")
            st.write(msg["refusal"])
            return

        if "llm_error" in msg:
            st.error("The LLM call failed (often the Groq free-tier rate limit). Wait a minute "
                     f"and try again. Retrieved chunks are still shown below.\n\n`{msg['llm_error'][:200]}`")

        # LLM answer first: it's what the user actually wants to read.
        if "answer" in msg:
            st.markdown(msg["answer"])
            st.caption("📚 **Sources:** " + " · ".join(msg["sources"]))

        # Show how the question was transformed before retrieval (if it was).
        used_memory = msg["standalone"] != msg["question"]
        used_rewrite = msg["search_query"] != msg["standalone"]
        if used_memory or used_rewrite:
            with st.expander("🔁 Query rewriting", expanded=latest):
                st.markdown(f"**Original:** {msg['question']}")
                if used_memory:
                    st.markdown(f"**Standalone (from conversation memory):** {msg['standalone']}")
                if used_rewrite:
                    st.markdown(f"**Search query (expanded):** {msg['search_query']}")

        # Retrieved chunks. Open by default only for the newest message when
        # there is no LLM answer (then the chunks ARE the answer).
        hits = msg["hits"]
        latency_ms = hits[0]["latency"] * 1000
        open_chunks = latest and "answer" not in msg
        with st.expander(f"🔎 Retrieved chunks: {msg['mode']}, {msg['strategy']}, {latency_ms:.0f} ms",
                         expanded=open_chunks):
            for i, h in enumerate(hits, start=1):
                if h["page"]:
                    where = f"{h['source']}, page {h['page']}"
                else:
                    where = h["source"]  # web pages have no page numbers
                st.markdown(f"**#{i} · score {h['score']:.3f} · {where}**")
                st.text(h["text"])

        with st.expander("ℹ️ How did this work?"):
            score_note = SCORE_EXPLANATIONS[msg["mode"]]
            st.markdown(f"""
1. **Guardrail:** an LLM classified the question as allowed / off-topic / medical advice.
2. **Memory:** follow-ups are rewritten into standalone questions using the last {st.session_state.memory.max_turns} turns.
3. **Query rewriting:** vague questions are expanded with guideline terms (used for search only).
4. **Retrieval ({msg['mode']})** over **{msg['strategy']}** chunks. Score = {score_note}.
5. **Generation:** `{MODEL}` (Groq) answered using ONLY those chunks, citing source and page.
""")


st.title("🥗 Nutrition Q&A")
st.caption("Answers grounded only in the USDA Dietary Guidelines 2020-2025, the WHO Healthy Diet "
           "fact sheet, and the Harvard Nutrition Source.")
if not llm_available:
    st.warning("GROQ_API_KEY not found in .env: only retrieval works (no answers, guardrails or rewriting).")

tab_ask, tab_compare, tab_browse, tab_ragas = st.tabs(
    ["Ask a Question", "Compare Strategies", "Browse Chunks", "RAGAS Evaluation"]
)

# =============================================================================
# Tab 1: Ask a Question
# =============================================================================
with tab_ask:
    col_settings, col_chat = st.columns([1, 3])

    with col_settings:
        mode = st.radio("Search mode", SEARCH_MODES)
        strategy = st.selectbox("Chunking strategy", list(STRATEGIES), index=1)  # fixed_512
        top_k = st.slider("Chunks to retrieve", 3, 10, 5)
        use_llm = st.toggle("Generate answer with LLM", value=llm_available, disabled=not llm_available)
        use_rewrite = st.toggle("Rewrite vague queries", value=llm_available, disabled=not llm_available)
        if st.button("🗑️ Clear conversation"):
            st.session_state.memory.clear()
            st.session_state.messages = []

        st.write("**Try an example:**")
        for q in EXAMPLE_QUESTIONS:
            if st.button(q, width="stretch"):
                st.session_state.pending_question = q

    with col_chat:
        # A question comes either from the chat box or from an example button.
        question = st.chat_input("Ask a nutrition question (follow-ups are fine)")
        if not question and "pending_question" in st.session_state:
            question = st.session_state.pending_question
            del st.session_state.pending_question  # use each example click only once

        if question:
            with st.spinner("Thinking..."):
                st.session_state.messages.append(
                    answer_question(question, mode, strategy, top_k, use_llm, use_rewrite))

        if not st.session_state.messages:
            st.info("Ask a question below or click an example on the left.")
        # Redraw the whole conversation; only the newest answer is expanded.
        messages = st.session_state.messages
        for i, msg in enumerate(messages):
            is_latest = (i == len(messages) - 1)
            show_message(msg, latest=is_latest)

# =============================================================================
# Tab 2: Compare Strategies (keyword hit rate, see evaluation/metrics.py)
# =============================================================================
with tab_compare:
    st.markdown("20 test questions, each with a keyword that must appear in the top-5 chunks. "
                "**Hit rate** = share of questions where it does.")
    c1, c2, c3 = st.columns(3)
    if c1.button("Run vector evaluation (all strategies)"):
        bar = st.progress(0.0)
        for i, s in enumerate(STRATEGIES):
            evaluate(retriever, s)
            bar.progress((i + 1) / len(STRATEGIES))
    if c2.button("Run hybrid evaluation (all strategies)"):
        bar = st.progress(0.0)
        for i, s in enumerate(STRATEGIES):
            evaluate_hybrid(retriever, s)
            bar.progress((i + 1) / len(STRATEGIES))
    if c3.button("Run re-ranking evaluation (fixed_512)"):
        with st.spinner("Loading cross-encoder and evaluating..."):
            evaluate_reranking(retriever, "fixed_512")

    rows = load_all_results()
    if rows:
        df = pd.DataFrame(rows)
        # Reshape into one row per strategy and one hit-rate column per search mode.
        pivot = df.pivot(index="strategy", columns="mode", values="hit_rate")
        st.subheader("Hit rate by strategy and search mode")
        st.dataframe(pivot.style.format("{:.0%}", na_rep="–"), width="stretch")

        st.subheader("All results")
        st.dataframe(df.style.format({"hit_rate": "{:.0%}", "avg_score": "{:.3f}",
                                      "avg_latency_ms": "{:.0f}"}, na_rep="–"),
                     width="stretch", hide_index=True)
        st.caption("avg_score is only comparable within one search mode: cosine, RRF and "
                   "cross-encoder scores are on different scales.")
    else:
        st.info("No results yet: click a button above.")

# =============================================================================
# Tab 3: Browse Chunks
# =============================================================================
with tab_browse:
    b1, b2 = st.columns([1, 2])
    browse_strategy = b1.selectbox("Strategy", list(STRATEGIES), index=4, key="browse_strategy")  # enriched
    keyword = b2.text_input("Filter by keyword", placeholder="e.g. sodium")

    retriever.ensure_built(browse_strategy)
    chunks = retriever.chunks[browse_strategy]
    if keyword:
        chunks = [c for c in chunks if keyword.lower() in c["text"].lower()]

    summary = f"**{len(chunks)}** chunks"
    if keyword:
        summary += f" containing '{keyword}'"
    if len(chunks) > 50:
        summary += " (showing first 50)"
    st.write(summary)

    for c in chunks[:50]:  # rendering thousands of chunks would freeze the page
        with st.expander(f"{c['id']} · {c['label']} · {len(c['text'])} chars"):
            left, right = st.columns(2)
            left.markdown("**text** (what the LLM sees)")
            left.text(c["text"])
            right.markdown("**embed_text** (what gets embedded)")
            right.text(c["embed_text"])

# =============================================================================
# Tab 4: RAGAS Evaluation (LLM-judged, see evaluation/ragas_eval.py)
# =============================================================================
with tab_ragas:
    st.markdown("10 questions with ground-truth answers, using **fixed_512**. Each answer is "
                f"scored 0-1 by `{MODEL}` acting as a judge. Takes a few minutes per run.")
    r1, r2 = st.columns(2)
    if r1.button("Run RAGAS without re-ranking", disabled=not llm_available):
        bar = st.progress(0.0)
        # bar.progress is passed in so run_ragas can move the bar after each question.
        run_ragas(retriever, use_reranking=False, generator=generator, progress=bar.progress)
    if r2.button("Run RAGAS with re-ranking", disabled=not llm_available):
        bar = st.progress(0.0)
        run_ragas(retriever, use_reranking=True, generator=generator, progress=bar.progress)

    ragas = load_ragas_results()  # {"without_reranking": {...}, "with_reranking": {...}}
    if ragas:
        # Table: one row per metric, one column per run.
        columns = {}
        for label, result in ragas.items():
            columns[label] = {m: result.get(m) for m in METRICS}
        table = pd.DataFrame(columns)
        st.dataframe(table.style.format("{:.2f}", na_rep="–"), width="stretch")

        if len(ragas) == 2:
            st.subheader("Effect of re-ranking")
            cols = st.columns(len(METRICS))
            for col, m in zip(cols, METRICS):
                before, after = ragas["without_reranking"][m], ragas["with_reranking"][m]
                col.metric(m.replace("_", " ").title(), f"{after:.2f}", f"{after - before:+.2f}")

        for label, r in ragas.items():
            with st.expander(f"Per-question details: {label}"):
                st.dataframe(pd.DataFrame(r.get("details", [])), width="stretch")
    else:
        st.info("No RAGAS results yet: click a button above.")
