"""
query.py — Graph-augmented retrieval (fully local, no API needed).
"""
import re
from typing import List

from graph import load_graph, find_matching_nodes, get_subgraph, subgraph_to_text

# ── Prompts ───────────────────────────────────────────────────────────────────

ANSWER_PROMPT = """You are a knowledgeable research assistant answering questions \
about academic papers. You have been given a context extracted from a knowledge \
graph built from the papers in the user's library.

User Question:
{question}

Knowledge Graph Context:
{context}

Instructions:
- Answer the question using the knowledge graph context as your primary source.
- Cite specific relationships when relevant (e.g. "According to the graph, X uses Y").
- If the context is insufficient, clearly state what is missing.
- Keep the answer concise and focused (3–6 sentences unless detail is needed).
"""

# ── Keyword extraction ────────────────────────────────────────────────────────

_STOPWORDS = {
    'what', 'how', 'which', 'where', 'when', 'who', 'why',
    'is', 'are', 'was', 'were', 'does', 'do', 'did',
    'the', 'a', 'an', 'and', 'or', 'but', 'not',
    'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from',
    'about', 'can', 'could', 'would', 'should',
    'has', 'have', 'had', 'be', 'been', 'being',
    'that', 'this', 'these', 'those', 'it', 'its',
    'tell', 'me', 'please', 'give', 'explain', 'describe', 'list',
    'any', 'all', 'some', 'use', 'used', 'using',
}


def extract_keywords(question: str) -> List[str]:
    """
    Simple keyword extraction: lowercase tokens, remove stopwords,
    keep words longer than 2 characters. Also keep bigrams.
    """
    tokens = re.findall(r'\b[a-zA-Z][a-zA-Z0-9\-]+\b', question.lower())
    keywords = [t for t in tokens if t not in _STOPWORDS and len(t) > 2]

    # Add bigrams for compound terms (e.g. "attention mechanism")
    bigrams = [f"{keywords[i]} {keywords[i+1]}" for i in range(len(keywords) - 1)]
    return keywords + bigrams


# ── Core pipeline ─────────────────────────────────────────────────────────────

def answer_question(question: str, hops: int = 2) -> str:
    """
    Full query pipeline:
      question → keywords → matching nodes → subgraph → LLM answer
    """
    G = load_graph()

    if G.number_of_nodes() == 0:
        return "The knowledge graph is empty. Run 'python main.py ingest' first."

    # Step 1 — keyword extraction
    keywords = extract_keywords(question)
    print(f"  Keywords : {keywords[:10]}")

    # Step 2 — node matching
    seed_nodes = find_matching_nodes(G, keywords)
    print(f"  Matched  : {seed_nodes[:8]}"
          + (f" … +{len(seed_nodes)-8} more" if len(seed_nodes) > 8 else ''))

    if not seed_nodes:
        # Fall back: return top-degree nodes as generic context
        print("  No direct match — using top-degree nodes as fallback context.")
        seed_nodes = sorted(G.nodes(), key=lambda n: G.degree(n), reverse=True)[:5]

    # Step 3 — subgraph retrieval
    subgraph = get_subgraph(G, seed_nodes, hops=hops)
    print(f"  Subgraph : {subgraph.number_of_nodes()} nodes, "
          f"{subgraph.number_of_edges()} edges")

    # Step 4 — return context directly (fully local, no LLM)
    context = subgraph_to_text(subgraph)

    if not context.strip():
        return "No relevant information found in the knowledge graph for your question."

    return (
        f"Based on the knowledge graph built from your papers:\n\n"
        f"{context}"
    )


# ── Interactive loop ──────────────────────────────────────────────────────────

def run_query() -> None:
    print("=" * 56)
    print("  PaperVerse Lite — Query Mode")
    print("=" * 56)
    print("  Type your question and press Enter.")
    print("  Commands: 'quit' | 'exit' | Ctrl-C to stop.\n")

    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in ('quit', 'exit', 'q', ':q'):
            print("Goodbye!")
            break

        print()
        try:
            answer = answer_question(question)
            print(f"\nAnswer:\n{answer}")
        except FileNotFoundError as e:
            print(f"\nError: {e}")
        except Exception as e:
            print(f"\nUnexpected error: {e}")

        print("\n" + "─" * 56 + "\n")
