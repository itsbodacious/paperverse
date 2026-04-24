import sys
import os
import subprocess
sys.path.insert(0, os.path.dirname(__file__))

# Download spaCy model if not available (needed for Streamlit Cloud)
try:
    import spacy
    spacy.load("en_core_web_sm")
except OSError:
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)

import json
import re
import fitz
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

st.set_page_config(page_title="PaperVerse Lite", page_icon="📚", layout="wide")
st.title("📚 PaperVerse Lite")
st.caption("NLP-powered knowledge graph explorer for academic papers.")


PAPERS_DIR = os.path.join(os.path.dirname(__file__), "papers")
TRIPLES_PATH = os.path.join(os.path.dirname(__file__), "triples.json")

SKIP_STARTS = ("figure", "table", "left:", "right:", "source:", "email",
               "appendix", "–", "•", "[", "http", "doi", "arxiv")

# ── Data loading ───────────────────────────────────────────────────────────────

@st.cache_resource
def load_data():
    sentences = []
    papers = set()
    if os.path.exists(PAPERS_DIR):
        for fname in sorted(os.listdir(PAPERS_DIR)):
            if not fname.lower().endswith(".pdf"):
                continue
            papers.add(fname)
            doc = fitz.open(os.path.join(PAPERS_DIR, fname))
            text = " ".join(page.get_text() for page in doc)
            doc.close()
            for part in re.split(r'(?<=[.!?])\s+', text):
                part = part.strip()
                if 60 < len(part) < 700:
                    sentences.append({"text": part, "source": fname})

    triples = []
    if os.path.exists(TRIPLES_PATH):
        with open(TRIPLES_PATH, encoding="utf-8") as f:
            triples = json.load(f)

    return sentences, list(papers), triples

@st.cache_resource
def build_tfidf(sentences):
    texts = [s["text"] for s in sentences]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix

def is_clean(text):
    words = text.strip().split()
    if len(words) > 4 or len(text) < 2:
        return False
    bad = {"in", "for", "to", "of", "at", "on", "as", "by", "from", "with",
           "the", "a", "an", "we", "it", "this", "that", "fig", "table",
           "section", "appendix", "eq", "ref", "using", "used"}
    if words[0].lower() in bad:
        return False
    lower_words = sum(1 for w in words if w and w[0].islower())
    if lower_words > 2:
        return False
    return True

# ── Load everything ────────────────────────────────────────────────────────────

sentences, papers, all_triples = load_data()
clean_triples = [t for t in all_triples if is_clean(t["head"]) and is_clean(t["tail"])]

if not sentences:
    st.error("No data found. Run `python main.py ingest` first in the paperverse folder.")
    st.stop()

vectorizer, tfidf_matrix = build_tfidf(sentences)

# Filter sentences for display
good_sentences = [s for s in sentences
                  if not s["text"].lower().startswith(SKIP_STARTS)]

st.success(
    f"**{len(papers)}** paper(s) · "
    f"**{len(good_sentences)}** sentences · "
    f"**{len(clean_triples)}** relationships · "
    f"TF-IDF index ready"
)

# ── Tabs ───────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Ask a Question", "🕸️ Knowledge Graph", "📄 Browse Papers", "📤 Upload Papers"])

# ── Tab 1: TF-IDF Search + Extractive QA ──────────────────────────────────────

with tab1:
    st.subheader("Ask a question about your papers")
    st.caption("Uses TF-IDF + cosine similarity to find the most relevant sentences.")

    question = st.text_input(
        "Your question:",
        placeholder="e.g. What is AliCPT? / What is dipole modulation? / What is Cohen-Macaulay?"
    )
    top_k = st.slider("Number of results", 3, 10, 5)

    DEF_PATTERNS = re.compile(
        r'\bis\s+a\b|\bis\s+an\b|\brefers\s+to\b|\bstands\s+for\b|'
        r'\bknown\s+as\b|\bdefined\s+as\b|\bdenotes\b|\bcalled\b|'
        r'\brepresents\b|\bdescribed\s+as\b|\btermed\b|,\s+a\s+|,\s+an\s+',
        re.I
    )
    IS_QUESTION = re.compile(r'\bwhat\s+is\b|\bwhat\s+are\b|\bdefine\b|\bexplain\b', re.I)
    STOPWORDS_Q = {"what","is","are","the","a","an","of","in","for","how","does","do","give","me"}

    if question.strip():
        is_def_query = bool(IS_QUESTION.search(question))

        # Extract keywords from question
        q_keywords = [w.lower().strip("?.,") for w in question.split()
                      if w.lower() not in STOPWORDS_Q and len(w) > 2]

        if is_def_query and q_keywords:
            keyword = q_keywords[-1]
            candidates = []
            for s in sentences:
                if s["text"].lower().startswith(SKIP_STARTS):
                    continue
                text = s["text"]
                text_lower = text.lower()
                if keyword not in text_lower:
                    continue

                score = 0.0
                kw_pos = text_lower.find(keyword)

                # Check if definitional language appears RIGHT AFTER the keyword
                after_kw = text[kw_pos:kw_pos + 80]
                if re.search(r'\)\s*,\s+a\s+|\)\s*,\s+an\s+|,\s+a\s+[A-Z]|is\s+a\s+|is\s+an\s+', after_kw):
                    score += 4.0

                # Keyword appears early in sentence = likely introducing it
                if kw_pos < len(text) * 0.4:
                    score += 1.5

                # Contains full expansion of acronym
                if re.search(r'\b[A-Z][a-z]+ [A-Z][a-z]+ [A-Z][a-z]+', text):
                    score += 1.0

                # Prefer focused sentences
                if 80 < len(text) < 350:
                    score += 0.5

                if score > 0:
                    candidates.append((score, s))

            # Fall back to TF-IDF if no definitional sentences found
            if not candidates:
                q_vec = vectorizer.transform([question])
                sims = cosine_similarity(q_vec, tfidf_matrix).flatten()
                ranked = np.argsort(sims)[::-1]
                for idx in ranked:
                    s = sentences[idx]
                    if not s["text"].lower().startswith(SKIP_STARTS):
                        candidates.append((sims[idx], s))
                    if len(candidates) >= top_k:
                        break

            candidates.sort(key=lambda x: x[0], reverse=True)
            results = candidates[:top_k]

        else:
            # For general questions — TF-IDF but only on sentences containing a keyword
            q_vec = vectorizer.transform([question])
            sims = cosine_similarity(q_vec, tfidf_matrix).flatten()
            ranked = np.argsort(sims)[::-1]
            results = []
            for idx in ranked:
                s = sentences[idx]
                if s["text"].lower().startswith(SKIP_STARTS):
                    continue
                text_lower = s["text"].lower()
                # Must contain at least one keyword
                if not any(kw in text_lower for kw in q_keywords):
                    continue
                results.append((sims[idx], s))
                if len(results) >= top_k:
                    break

        if not results:
            st.warning("No relevant sentences found. Try rephrasing your question.")
        else:
            best_score, best = results[0]
            st.markdown("### Answer")
            st.info(f"**{best['text']}**")
            st.caption(f"Source: {best['source'].replace('.pdf','')} | Score: {best_score:.2f}")

            if len(results) > 1:
                st.markdown("### Supporting Evidence")
                for score, s in results[1:]:
                    st.markdown(f"> {s['text']}")
                    st.caption(f"Source: {s['source'].replace('.pdf','')} | Score: {score:.2f}")
                    st.divider()

# ── Tab 2: Interactive Knowledge Graph ────────────────────────────────────────

with tab2:
    st.subheader("Knowledge Graph Explorer")
    st.caption("Entities extracted via spaCy NER and dependency parsing.")

    col1, col2 = st.columns([2, 1])
    with col1:
        filter_kw = st.text_input("Filter by keyword:", placeholder="e.g. AliCPT / ring / CMB")
    with col2:
        max_nodes = st.slider("Max nodes", 20, 150, 60)

    if clean_triples:
        if filter_kw.strip():
            kw = filter_kw.lower()
            display_triples = [t for t in clean_triples
                               if kw in t["head"].lower() or kw in t["tail"].lower()
                               or kw in t["relation"].lower()]
        else:
            display_triples = clean_triples

        from collections import Counter
        node_counts = Counter()
        for t in display_triples:
            node_counts[t["head"]] += 1
            node_counts[t["tail"]] += 1

        top_nodes = set(n for n, _ in node_counts.most_common(max_nodes))
        display_triples = [t for t in display_triples
                           if t["head"] in top_nodes and t["tail"] in top_nodes]

        if not display_triples:
            st.warning("No matching relationships. Try a different keyword.")
        else:
            net = Network(height="580px", width="100%",
                          bgcolor="#0e1117", font_color="white", directed=True)
            net.barnes_hut(spring_length=120, spring_strength=0.04,
                           damping=0.09, overlap=0)

            added = set()
            for t in display_triples[:400]:
                for node in [t["head"], t["tail"]]:
                    if node not in added:
                        size = 12 + min(node_counts[node] * 4, 30)
                        color = "#4a9eff" if node_counts[node] > 2 else "#7ec8e3"
                        net.add_node(node, label=node, size=size, color=color,
                                     title=f"{node}\nConnections: {node_counts[node]}")
                        added.add(node)
                net.add_edge(t["head"], t["tail"],
                             label=t["relation"].split(";")[0][:18],
                             color="#555555", arrows="to", width=1.2)

            graph_path = os.path.join(os.path.dirname(__file__), "graph_vis.html")
            net.save_graph(graph_path)
            with open(graph_path, "r", encoding="utf-8") as f:
                html = f.read()
            components.html(html, height=600)
            st.caption(f"{len(added)} nodes · {len(display_triples)} edges shown")
    else:
        st.info("No relationships found. Run ingest first.")

# ── Tab 3: Browse Papers ───────────────────────────────────────────────────────

with tab3:
    st.subheader("Browse Papers")
    if papers:
        for fname in sorted(papers):
            fpath = os.path.join(PAPERS_DIR, fname)
            with open(fpath, "rb") as f:
                pdf_bytes = f.read()
            st.download_button(
                label=f"📄 {fname}",
                data=pdf_bytes,
                file_name=fname,
                mime="application/pdf",
            )
    else:
        st.info("No papers loaded.")

with tab4:
    st.subheader("Upload New Papers")
    st.caption("Upload PDFs here, then run `python main.py ingest` in your terminal to process them.")

    uploaded = st.file_uploader("Choose PDF file(s)", type="pdf", accept_multiple_files=True)
    if uploaded:
        saved = []
        for f in uploaded:
            dest = os.path.join(PAPERS_DIR, f.name)
            os.makedirs(PAPERS_DIR, exist_ok=True)
            with open(dest, "wb") as out:
                out.write(f.read())
            saved.append(f.name)
        if saved:
            st.success(f"Saved {len(saved)} file(s): {', '.join(saved)}")
            st.info("Now run this in your terminal to update the graph:\n```\ncd E:\\projectcs\\paperverse\npython main.py ingest\n```\nThen refresh this page.")

    st.divider()
    st.markdown("**Papers currently in library:**")
    if os.path.exists(PAPERS_DIR):
        for fname in sorted(os.listdir(PAPERS_DIR)):
            if fname.lower().endswith(".pdf"):
                st.markdown(f"- {fname}")
