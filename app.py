import os
import re
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

from dotenv import load_dotenv
import streamlit as st

# Load environment variables from .env file
load_dotenv()
import requests
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Robust web extraction (optional)
try:
    import trafilatura
except Exception:
    trafilatura = None

# Local neural embeddings
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

# Optional neural generation (Google Gemini)
try:
    import google.generativeai as genai
except Exception:
    genai = None


st.set_page_config(page_title="AI Business Builder: AI Chatbot", page_icon="🤖", layout="wide")


# ONLINE knowledge base
DEFAULT_URLS = [
    "https://online.hbs.edu/blog/post/ai-business-strategy",
    "https://www.sba.gov/business-guide/plan-your-business",
    "https://www.nist.gov/itl/ai-risk-management-framework",
]

# Internal retrieval defaults
CHUNK_SIZE = 1000
OVERLAP = 180
TOP_K = 6

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"


@dataclass
class SourceDoc:
    url: str
    title: str
    text: str


@dataclass
class Chunk:
    url: str
    title: str
    idx: int
    text: str


def fetch_url(url: str, timeout: int = 25) -> str:
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    r.raise_for_status()
    return r.text


def extract_title(html: str, url: str) -> str:
    m = re.search(r"(?is)<title[^>]*>(.*?)</title>", html)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()[:180]
    return url


def extract_main_text(html: str, url: str) -> str:
    if trafilatura is not None:
        extracted = trafilatura.extract(html, url=url, include_comments=False, include_tables=False)
        if extracted:
            return extracted
    # Fallback: crude removal of tags
    html = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", html)
    html = re.sub(r"(?is)<.*?>", " ", html)
    html = re.sub(r"\s+", " ", html).strip()
    return html


@st.cache_data(show_spinner=False, ttl=3600)
def load_sources(urls: List[str]) -> Tuple[List[SourceDoc], List[Dict[str, Any]]]:
    docs: List[SourceDoc] = []
    failures: List[Dict[str, Any]] = []
    for url in urls:
        try:
            html = fetch_url(url)
            title = extract_title(html, url)
            text = extract_main_text(html, url).strip()

            if len(text) > 220_000:
                text = text[:220_000]
            if len(text) < 800:
                raise RuntimeError("Extracted text too short (blocked / JS-heavy / paywalled).")

            docs.append(SourceDoc(url=url, title=title, text=text))
        except Exception as e:
            failures.append({"url": url, "error": str(e)})
    return docs, failures


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        j = min(n, i + chunk_size)
        parts.append(text[i:j])
        i = j - overlap if (j - overlap) > i else j
    return parts


def build_chunks(docs: List[SourceDoc]) -> List[Chunk]:
    chunks: List[Chunk] = []
    for d in docs:
        for i, p in enumerate(chunk_text(d.text, chunk_size=CHUNK_SIZE, overlap=OVERLAP)):
            chunks.append(Chunk(url=d.url, title=d.title, idx=i, text=p))
    return chunks


@st.cache_resource(show_spinner=False)
def get_embedder():
    if SentenceTransformer is None:
        return None
    return SentenceTransformer("all-MiniLM-L6-v2")


def embed_texts_local(embedder, texts: List[str]) -> np.ndarray:
    vecs = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.array(vecs, dtype=np.float32)


def top_k_retrieve(query_vec: np.ndarray, chunk_vecs: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    sims = cosine_similarity(query_vec.reshape(1, -1), chunk_vecs).ravel()
    top_idx = sims.argsort()[-k:][::-1]
    return top_idx, sims[top_idx]


def safe_trim(text: str, max_chars: int = 1400) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars] + ("…" if len(text) > max_chars else "")


def build_prompt(question: str, contexts: List[Chunk]) -> Tuple[str, str]:
    system = (
        "You are an expert in building businesses with AI. "
        "Use ONLY the provided web excerpts. "
        "If something is missing, say what is missing and what sources to add. "
        "Give a direct answer, then a step-by-step plan, then 2 concrete examples (idea, AI use, pricing), "
        "then risks/ethics. Cite sources as [S1], [S2]..."
    )
    ctx = []
    for i, c in enumerate(contexts, start=1):
        ctx.append(f"[S{i}] {c.title}\nURL: {c.url}\nExcerpt: {safe_trim(c.text)}\n")
    user = f"QUESTION:\n{question}\n\nWEB EXCERPTS:\n{''.join(ctx)}"
    return system, user


def generate_with_gemini(question: str, contexts: List[Chunk]) -> str:
    if genai is None:
        return ""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        return ""
    try:
        genai.configure(api_key=key)
        model = genai.GenerativeModel(
            model_name=os.getenv("GEMINI_MODEL", "gemini-1.5-flash"),
            generation_config={"temperature": 0.3}
        )
        system, user = build_prompt(question, contexts)
        # Combine system and user prompts for Gemini
        full_prompt = f"{system}\n\n{user}"
        resp = model.generate_content(full_prompt)
        return resp.text
    except Exception as e:
        error_msg = str(e)
        if "429" in error_msg or "ResourceExhausted" in error_msg or "quota" in error_msg.lower():
            return ""  # Return empty to trigger retrieval-only fallback
        # For other errors, also return empty to gracefully degrade
        return ""


def retrieval_only_answer(contexts: List[Chunk], reason: str = "no_key") -> str:
    blocks = []
    if reason == "no_key":
        blocks.append("Gemini generation is not enabled (no GEMINI_API_KEY).")
    elif reason == "quota_exceeded":
        blocks.append("⚠️ **Gemini API quota exceeded.** Showing retrieval-only results.")
        blocks.append("")
        blocks.append("**Solutions:**")
        blocks.append("- Wait a few minutes and try again (rate limits reset quickly)")
        blocks.append("- Try a different model in .env file: `GEMINI_MODEL=gemini-1.5-flash`")
        blocks.append("- Check your usage at: https://ai.dev/rate-limit")
        blocks.append("")
    blocks.append("Here are the most relevant excerpts found from the online sources:\n")
    for i, c in enumerate(contexts, start=1):
        blocks.append(f"**[S{i}] {c.title}**\n\n{safe_trim(c.text, 800)}\n\n_Source: {c.url}_\n")
    if reason == "no_key":
        blocks.append("\nTo enable full synthesized answers: set `GEMINI_API_KEY` in .env file and restart Streamlit.")
    return "\n".join(blocks)


SUGGESTIONS = [
    "Give me a complete end-to-end overview of how to build a business with AI.",
    "Give me 10 AI business ideas with target users, value proposition, and pricing options.",
    "How do I validate demand for an AI product in 14 days? Give an actionable plan.",
    "How do I choose between an AI SaaS vs AI agency/service model?",
    "What does a good AI MVP look like? Tech stack, timeline, and budget ranges.",
    "How do I price an AI product? Compare subscription, usage-based, and hybrid pricing.",
    "How do I get my first customers (GTM) for an AI product? Give steps + examples.",
    "What data do I need, and how do I manage privacy/compliance risks?",
    "What KPIs should I track to measure ROI from an AI business/product?",
    "What are the biggest reasons AI startups fail and how do I reduce the risk?",
]


def main():
    st.title("AI Business Builder: AI Chatbot 🤖")
    st.write("This chatbot helps you explore how to build a business using AI.")
    st.write("Ask questions about AI business ideas, validation, pricing, strategy, risks, or growth.")
    st.write("Type your question or click a suggested one below to get started.")
    st.divider()

    with st.spinner("Loading online sources..."):
        docs, failures = load_sources(DEFAULT_URLS)

    if not docs:
        st.error("All sources failed to load (blocked or JS-heavy pages).")
        st.info("Edit DEFAULT_URLS in app.py to use sources that allow extraction.")
        if failures:
            st.code("\n".join([f"{f['url']} -> {f['error']}" for f in failures])[:5000])
        st.stop()

    chunks = build_chunks(docs)
    if not chunks:
        st.error("Sources loaded but could not be chunked.")
        st.stop()

    embedder = get_embedder()
    if embedder is None:
        st.error("Missing dependency: sentence-transformers. Install requirements.txt then rerun.")
        st.stop()

    @st.cache_resource(show_spinner=False)
    def embed_all(texts: List[str]) -> np.ndarray:
        return embed_texts_local(embedder, texts)

    with st.spinner("Preparing neural index... (first run may take a bit)"):
        chunk_vecs = embed_all([c.text for c in chunks])

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Ask me anything about building a business with AI."}
        ]

    def handle_question(q: str):
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)

        q_vec = embed_texts_local(embedder, [q])[0]
        top_idx, _ = top_k_retrieve(q_vec, chunk_vecs, k=TOP_K)
        contexts = [chunks[i] for i in top_idx.tolist()]

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = generate_with_gemini(q, contexts)
                if not answer:
                    # Check if API key exists to determine reason for fallback
                    has_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
                    reason = "quota_exceeded" if has_key else "no_key"
                    answer = retrieval_only_answer(contexts, reason)
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})

    # History
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    # Enter-to-send input
    question = st.chat_input("Type your question and press Enter…")
    if question:
        handle_question(question)
        st.stop()

    # Suggestions AFTER chat input
    st.subheader("Question suggestions")
    st.caption("Click a question to send it immediately.")

    c1, c2 = st.columns(2)
    for i, s in enumerate(SUGGESTIONS):
        col = c1 if i % 2 == 0 else c2
        if col.button(s, use_container_width=True, key=f"sug_{i}"):
            handle_question(s)
            st.stop()

    st.divider()
    st.caption("Click Enter to send your request.")


if __name__ == "__main__":
    main()