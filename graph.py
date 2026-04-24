"""
graph.py — Build, persist, query, and visualize the knowledge graph.
"""
import os
import json
import pickle
from typing import List, Dict, Set

import networkx as nx

from utils import normalize_entity

GRAPH_PATH = "knowledge_graph.pkl"
TRIPLES_PATH = "triples.json"


# ── Build ─────────────────────────────────────────────────────────────────────

def build_graph(triples: List[Dict[str, str]]) -> nx.DiGraph:
    """
    Build a directed graph from a list of (head, relation, tail) triples.
    Nodes are normalized entities. Parallel edges on the same (head, tail)
    pair merge their relation labels.
    """
    G = nx.DiGraph()

    for triple in triples:
        head = normalize_entity(triple['head'])
        tail = normalize_entity(triple['tail'])
        relation = triple.get('relation', 'related_to').lower().strip()

        if not head or not tail or head == tail:
            continue

        # Track how many times each entity appears
        for node in (head, tail):
            if G.has_node(node):
                G.nodes[node]['mentions'] = G.nodes[node].get('mentions', 1) + 1
            else:
                G.add_node(node, mentions=1)

        if G.has_edge(head, tail):
            # Merge relation labels rather than overwrite
            existing = G.edges[head, tail]['relation']
            if relation not in existing.split('; '):
                G.edges[head, tail]['relation'] = existing + '; ' + relation
        else:
            G.add_edge(head, tail, relation=relation)

    return G


# ── Persist ───────────────────────────────────────────────────────────────────

def save_graph(G: nx.DiGraph, path: str = GRAPH_PATH) -> None:
    with open(path, 'wb') as f:
        pickle.dump(G, f)
    print(f"[graph] Saved -> {path}  "
          f"({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)")


def load_graph(path: str = GRAPH_PATH) -> nx.DiGraph:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Graph file not found: '{path}'\n"
            "Run  python main.py ingest  first."
        )
    with open(path, 'rb') as f:
        G = pickle.load(f)
    print(f"[graph] Loaded ← {path}  "
          f"({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)")
    return G


def save_triples(triples: List[Dict], path: str = TRIPLES_PATH) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(triples, f, indent=2, ensure_ascii=False)
    print(f"[graph] Triples saved -> {path}  ({len(triples)} triples)")


# ── Query helpers ─────────────────────────────────────────────────────────────

def find_matching_nodes(G: nx.DiGraph, keywords: List[str]) -> List[str]:
    """
    Return graph nodes whose name contains any keyword, or vice-versa.
    Case-insensitive substring match.
    """
    matched: Set[str] = set()
    all_nodes = list(G.nodes())

    for kw in keywords:
        kw_lower = kw.lower()
        for node in all_nodes:
            if kw_lower in node or node in kw_lower:
                matched.add(node)

    return list(matched)


def get_subgraph(G: nx.DiGraph, seed_nodes: List[str], hops: int = 2) -> nx.DiGraph:
    """
    BFS outward from seed_nodes for `hops` levels (both directions).
    Returns the induced subgraph.
    """
    frontier: Set[str] = set(n for n in seed_nodes if G.has_node(n))
    visited: Set[str] = set(frontier)

    for _ in range(hops):
        next_frontier: Set[str] = set()
        for node in frontier:
            if G.has_node(node):
                next_frontier.update(G.successors(node))
                next_frontier.update(G.predecessors(node))
        new_nodes = next_frontier - visited
        visited.update(new_nodes)
        frontier = new_nodes

    return G.subgraph(visited).copy()


def subgraph_to_text(subgraph: nx.DiGraph, max_edges: int = 60) -> str:
    """Render a subgraph as a readable bullet list for LLM context."""
    if subgraph.number_of_nodes() == 0:
        return "No relevant entities found in the knowledge graph."

    nodes_str = ', '.join(sorted(subgraph.nodes())[:40])
    lines = [
        f"Entities ({subgraph.number_of_nodes()}): {nodes_str}",
        "",
        "Relationships:",
    ]
    edges = list(subgraph.edges(data=True))[:max_edges]
    for u, v, data in edges:
        rel = data.get('relation', 'related_to')
        lines.append(f"  • {u}  --[{rel}]-->  {v}")

    if subgraph.number_of_edges() > max_edges:
        lines.append(f"  ... ({subgraph.number_of_edges() - max_edges} more edges omitted)")

    return '\n'.join(lines)


# ── Visualization ─────────────────────────────────────────────────────────────

def visualize_graph(G: nx.DiGraph, max_nodes: int = 60, output: str = "graph.png") -> None:
    """
    Save a spring-layout visualization of the top-degree nodes to a PNG file.
    Requires matplotlib.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[graph] matplotlib not installed. Run: pip install matplotlib")
        return

    if G.number_of_nodes() == 0:
        print("[graph] Graph is empty — nothing to visualize.")
        return

    # Trim to top nodes by total degree
    if G.number_of_nodes() > max_nodes:
        top = sorted(G.nodes(), key=lambda n: G.degree(n), reverse=True)[:max_nodes]
        G = G.subgraph(top).copy()

    fig, ax = plt.subplots(figsize=(18, 13))
    pos = nx.spring_layout(G, k=2.5, seed=42)

    node_sizes = [300 + G.nodes[n].get('mentions', 1) * 80 for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes,
                           node_color='steelblue', alpha=0.85, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=7, font_color='white', ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color='#888888',
                           arrows=True, arrowsize=12, alpha=0.55,
                           connectionstyle='arc3,rad=0.1', ax=ax)
    edge_labels = {(u, v): d['relation'][:22] for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=6, ax=ax)

    ax.set_title("PaperVerse Lite — Knowledge Graph", fontsize=15, pad=14)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[graph] Visualization saved -> {output}")
