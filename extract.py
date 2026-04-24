"""
extract.py — Local NLP-based entity and relation extraction using spaCy.
Uses NER + noun chunks + dependency parsing. No API required.
"""
import re
from typing import List, Dict
import spacy

_nlp = None

def get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


# Academic entities we care about
VALID_NER = {"ORG", "PERSON", "GPE", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "NORP"}

# Skip generic/noisy tokens
SKIP_TOKENS = {
    "we", "they", "it", "this", "that", "these", "those", "there",
    "paper", "work", "result", "results", "section", "figure", "table",
    "eq", "equation", "proof", "theorem", "lemma", "corollary", "remark",
    "note", "example", "definition", "proposition"
}


def _is_good_entity(text: str) -> bool:
    text = text.strip()
    if len(text) < 2 or len(text) > 60:
        return False
    words = text.split()
    if len(words) > 5:
        return False
    if words[0].lower() in SKIP_TOKENS:
        return False
    # Must have at least one meaningful character
    if not re.search(r'[A-Za-z]{2}', text):
        return False
    return True


def extract_triples(text: str) -> List[Dict[str, str]]:
    """
    Extract (head, relation, tail) triples using:
    1. NER-based entity pairs + sentence verb
    2. Subject-verb-object dependency parsing
    3. Noun chunk co-occurrence with action verbs
    """
    if not text.strip():
        return []

    nlp = get_nlp()
    doc = nlp(text[:4000])
    triples = []

    for sent in doc.sents:
        sent_text = sent.text.strip()
        if len(sent_text) < 20:
            continue

        # --- Strategy 1: NER entity pairs via root verb ---
        ner_ents = [e for e in sent.ents if e.label_ in VALID_NER
                    and _is_good_entity(e.text)]
        root_verb = next((t for t in sent if t.dep_ == "ROOT"
                          and t.pos_ == "VERB"), None)

        if root_verb and len(ner_ents) >= 2:
            for i in range(len(ner_ents) - 1):
                h = ner_ents[i].text.strip()
                tl = ner_ents[i + 1].text.strip()
                if _is_good_entity(h) and _is_good_entity(tl):
                    triples.append({
                        "head": h,
                        "relation": root_verb.lemma_.lower(),
                        "tail": tl,
                    })

        # --- Strategy 2: Subject-Verb-Object dependency triples ---
        for token in sent:
            if token.dep_ not in ("nsubj", "nsubjpass"):
                continue
            verb = token.head
            if verb.pos_ != "VERB":
                continue
            subj = token.text.strip()
            if not _is_good_entity(subj) or subj.lower() in SKIP_TOKENS:
                continue

            for child in verb.children:
                if child.dep_ not in ("dobj", "attr", "acomp"):
                    continue
                # Build object phrase (head + compounds)
                obj_words = [child.text] + [
                    c.text for c in child.children
                    if c.dep_ in ("compound", "amod") and c.i < child.i
                ]
                obj = " ".join(obj_words[:3]).strip()
                if _is_good_entity(obj) and obj.lower() not in SKIP_TOKENS:
                    triples.append({
                        "head": subj,
                        "relation": verb.lemma_.lower(),
                        "tail": obj,
                    })

        # --- Strategy 3: Noun chunk co-occurrence with action verbs ---
        chunks = [c for c in sent.noun_chunks
                  if _is_good_entity(c.text)
                  and c.root.dep_ in ("nsubj", "dobj", "attr", "pobj")]
        if len(chunks) >= 2 and root_verb:
            for i in range(len(chunks) - 1):
                h = chunks[i].text.strip()
                tl = chunks[i + 1].text.strip()
                if h != tl and _is_good_entity(h) and _is_good_entity(tl):
                    triples.append({
                        "head": h,
                        "relation": root_verb.lemma_.lower(),
                        "tail": tl,
                    })

    # Deduplicate
    seen = set()
    clean = []
    for t in triples:
        key = (t["head"].lower(), t["relation"], t["tail"].lower())
        if key not in seen:
            seen.add(key)
            clean.append(t)

    return clean
