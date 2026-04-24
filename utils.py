"""
utils.py — Text cleaning, chunking, and entity normalization utilities.
"""
import re
from typing import List


def clean_text(text: str) -> str:
    """Remove excessive whitespace and non-printable characters."""
    # Remove non-ASCII except common punctuation
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)
    # Collapse multiple spaces/newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 80) -> List[str]:
    """
    Split text into overlapping word-based chunks.
    chunk_size and overlap are measured in words (rough token proxy).
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = ' '.join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap

    return chunks


def normalize_entity(entity: str) -> str:
    """
    Normalize an entity string:
    - Lowercase
    - Strip surrounding whitespace and punctuation
    - Collapse internal whitespace
    """
    entity = entity.lower().strip()
    entity = entity.strip('.,;:!?"\'()')
    entity = re.sub(r'\s+', ' ', entity)
    return entity


def deduplicate_triples(triples: List[dict]) -> List[dict]:
    """Remove exact duplicate triples."""
    seen = set()
    unique = []
    for t in triples:
        key = (t['head'], t['relation'], t['tail'])
        if key not in seen:
            seen.add(key)
            unique.append(t)
    return unique
