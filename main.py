"""
main.py — CLI entry point for PaperVerse Lite.

Usage:
    python main.py ingest        # Process PDFs → build knowledge graph
    python main.py query         # Interactive Q&A over the graph
    python main.py visualize     # Export graph.png visualization
    python main.py stats         # Show graph statistics
"""
import sys
import argparse
import os

# Load .env before anything else
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv optional; user can export vars manually


# ── CLI definition ────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='paperverse',
        description='PaperVerse Lite — Graph-Augmented Academic Paper QA',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  ingest       Process PDFs in ./papers  →  build knowledge graph
  query        Interactive question-answering over the graph
  visualize    Save knowledge graph image to graph.png
  stats        Print graph statistics

Environment variables:
  OPENAI_API_KEY     Your OpenAI API key   (priority over Anthropic)
  ANTHROPIC_API_KEY  Your Anthropic API key
  OPENAI_MODEL       Override model (default: gpt-4o-mini)
  ANTHROPIC_MODEL    Override model (default: claude-haiku-4-5-20251001)

Examples:
  python main.py ingest
  python main.py query
  python main.py visualize
  python main.py stats
        """,
    )
    parser.add_argument(
        'command',
        choices=['ingest', 'query', 'visualize', 'stats'],
        help='Command to run',
    )
    return parser


# ── Command handlers ──────────────────────────────────────────────────────────

def cmd_ingest():
    from ingest import run_ingest
    run_ingest()


def cmd_query():
    from query import run_query
    run_query()


def cmd_visualize():
    from graph import load_graph, visualize_graph
    print("Loading graph …")
    G = load_graph()
    visualize_graph(G)


def cmd_stats():
    import networkx as nx
    from graph import load_graph

    G = load_graph()
    print("\n── Knowledge Graph Statistics ──────────────────")
    print(f"  Nodes (entities)    : {G.number_of_nodes():,}")
    print(f"  Edges (relations)   : {G.number_of_edges():,}")

    if G.number_of_nodes() == 0:
        return

    degrees = dict(G.degree())
    top10 = sorted(degrees, key=degrees.get, reverse=True)[:10]
    print(f"\n  Top 10 entities by degree:")
    for node in top10:
        print(f"    {degrees[node]:3d}  {node}")

    # Weakly-connected components
    wcc = list(nx.weakly_connected_components(G))
    print(f"\n  Connected components: {len(wcc)}")
    largest = max(wcc, key=len)
    print(f"  Largest component   : {len(largest)} nodes")
    print("─" * 48)


# ── Entry ─────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        build_parser().print_help()
        sys.exit(0)

    args = build_parser().parse_args()

    dispatch = {
        'ingest': cmd_ingest,
        'query': cmd_query,
        'visualize': cmd_visualize,
        'stats': cmd_stats,
    }
    dispatch[args.command]()


if __name__ == '__main__':
    main()
