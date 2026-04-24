"""
ingest.py — PDF loading, text extraction, chunking, and graph construction.
"""
import os
from typing import List, Dict

from tqdm import tqdm

from utils import clean_text, chunk_text, deduplicate_triples
from extract import extract_triples
from graph import build_graph, save_graph, save_triples

PAPERS_DIR = "papers"
MAX_CHUNKS_PER_PAPER = 12   # Limit API calls per paper (raise for thorough runs)


# ── PDF loading ───────────────────────────────────────────────────────────────

def load_pdf(path: str) -> str:
    """Extract and clean text from a single PDF using PyMuPDF."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("PyMuPDF not installed. Run: pip install PyMuPDF")

    try:
        doc = fitz.open(path)
        pages = []
        for page in doc:
            pages.append(page.get_text())
        doc.close()
        full_text = '\n'.join(pages)
        return clean_text(full_text)
    except Exception as e:
        print(f"  [ingest] Error reading {os.path.basename(path)}: {e}")
        return ''


# ── Per-paper pipeline ────────────────────────────────────────────────────────

def process_paper(pdf_path: str) -> List[Dict]:
    """
    Full pipeline for one PDF:
      load → chunk → extract triples → return list of dicts
    """
    filename = os.path.basename(pdf_path)
    print(f"\n  Processing: {filename}")

    text = load_pdf(pdf_path)
    if not text:
        print(f"  [ingest] Skipping — no text extracted.")
        return []

    char_count = len(text)
    chunks = chunk_text(text, chunk_size=600, overlap=80)
    selected = chunks[:MAX_CHUNKS_PER_PAPER]

    print(f"  {char_count:,} chars  ->  {len(chunks)} chunks  "
          f"(using {len(selected)})")

    paper_triples: List[Dict] = []
    for chunk in tqdm(selected, desc="    Extracting", leave=False):
        triples = extract_triples(chunk)
        paper_triples.extend(triples)

    paper_triples = deduplicate_triples(paper_triples)
    print(f"  >> {len(paper_triples)} triples extracted")
    return paper_triples


# ── Main entry ────────────────────────────────────────────────────────────────

def run_ingest(papers_dir: str = PAPERS_DIR) -> None:
    print("=" * 56)
    print("  PaperVerse Lite — Ingest Pipeline")
    print("=" * 56)

    # Ensure papers directory exists
    if not os.path.exists(papers_dir):
        os.makedirs(papers_dir)
        print(f"\n[ingest] Created '{papers_dir}/' directory.")
        print("  Drop your PDF files there and run ingest again.")
        return

    pdf_files = sorted(
        f for f in os.listdir(papers_dir) if f.lower().endswith('.pdf')
    )

    if not pdf_files:
        print(f"\n[ingest] No PDF files found in '{papers_dir}/'.")
        print("  Add some papers and try again.")
        return

    print(f"\n[ingest] Found {len(pdf_files)} PDF(s) in '{papers_dir}/'")

    all_triples: List[Dict] = []

    for pdf_file in tqdm(pdf_files, desc="PDFs", unit="file"):
        pdf_path = os.path.join(papers_dir, pdf_file)
        triples = process_paper(pdf_path)
        all_triples.extend(triples)

    all_triples = deduplicate_triples(all_triples)

    if not all_triples:
        print("\n[ingest] No triples extracted. "
              "Check your API key and paper content.")
        return

    print(f"\n[ingest] Total unique triples: {len(all_triples)}")

    # Build and persist graph
    print("\n[ingest] Building knowledge graph …")
    G = build_graph(all_triples)
    save_graph(G)
    save_triples(all_triples)

    print(f"\n[ingest] Done!  "
          f"{G.number_of_nodes()} entities, {G.number_of_edges()} relationships.")
    print("  Next: python main.py query")
