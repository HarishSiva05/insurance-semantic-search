"""Keyword vs semantic vs hybrid search over a small set of insurance FAQs.

    python demo.py "lump-sum payout if I get cancer"   compare the three searches
    python demo.py --eval                              score them on data/eval.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss  # after torch: loading faiss first segfaults when the model runs on CPU (two OpenMP libraries)

DATA = Path(__file__).parent / "data"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
METHODS = ("keyword", "semantic", "hybrid")


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def rrf(rankings, k=60):
    """Reciprocal rank fusion: merge ranked lists, rewarding items near the top of any list."""
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0) + 1 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


class FaqSearch:
    def __init__(self, faqs):
        self.faqs = faqs
        # Each FAQ answer is short, so the title plus the answer is one chunk.
        chunks = [f"{f['title']}. {f['text']}" for f in faqs]
        self.bm25 = BM25Okapi([tokenize(c) for c in chunks])
        self.model = SentenceTransformer(MODEL)
        vectors = self.model.encode(chunks, normalize_embeddings=True)
        # Inner product on unit-length vectors is cosine similarity.
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def keyword(self, query, k=3):
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(-scores)[:k] if scores[i] > 0]

    def semantic(self, query, k=3):
        _, ids = self.index.search(self.model.encode([query], normalize_embeddings=True), k)
        return [int(i) for i in ids[0]]

    def hybrid(self, query, k=3, pool=10):
        return rrf([self.keyword(query, pool), self.semantic(query, pool)])[:k]


def evaluate(search, questions):
    n = len(questions)
    print(f"{'search':<10}{'1st':>8}{'top 3':>8}{'MRR':>7}")
    for name in METHODS:
        first = top3 = rr = 0
        for q in questions:
            ids = [search.faqs[i]["id"] for i in getattr(search, name)(q["question"], k=10)]
            if q["answer"] in ids:
                pos = ids.index(q["answer"])
                first += pos == 0
                top3 += pos < 3
                rr += 1 / (pos + 1)
        print(f"{name:<10}{first:>5}/{n}{top3:>5}/{n}{rr / n:>7.2f}")


def main():
    search = FaqSearch(json.loads((DATA / "faqs.json").read_text()))
    if sys.argv[1:] == ["--eval"]:
        evaluate(search, json.loads((DATA / "eval.json").read_text()))
    elif sys.argv[1:]:
        query = " ".join(sys.argv[1:])
        for name in METHODS:
            hits = getattr(search, name)(query)
            print(f"\n{name}:")
            print("\n".join(f"  {search.faqs[i]['title']}" for i in hits) or "  (no matching words)")
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
