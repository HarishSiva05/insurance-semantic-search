# Insurance FAQ search: keyword vs semantic vs hybrid

People rarely ask about insurance in the words a policy uses. This demo searches 38 plain-language insurance FAQs three ways and scores each on 28 test questions, most of them phrased in everyday words.

## Results

| Search | Right FAQ first | Right FAQ in top 3 | MRR |
|---|---|---|---|
| Keyword (BM25) | 13 / 28 | 18 / 28 | 0.61 |
| Semantic (embeddings + FAISS) | 19 / 28 | 26 / 28 | 0.79 |
| Hybrid (both, merged with RRF) | 19 / 28 | 24 / 28 | 0.79 |

MRR (mean reciprocal rank) scores 1 when the right FAQ is first, 1/2 when it is second, and so on, and 0 when it is not in the top 10.

Semantic search wins on everyday wording. Asked "I quit vaping last year. Can I get cheaper rates?", keyword search puts "How much life insurance do I need?" first, while semantic search goes straight to "Smoker and non-smoker rates". Keyword search wins on exact terms: for "irrevocable beneficiary" it ranks "Changing your beneficiary" first, where semantic search puts it second. Hybrid search gets both of those right and ties semantic search on first place and MRR, but it does worse on top 3: when keyword search ranks the right FAQ low or misses it, merging pushes it down. "Insurance that pays me if I'm too sick to work" is third with semantic search and seventh with hybrid.

## How it works

1. **Chunks:** each FAQ answer is short, so its title plus the answer is one chunk. Longer documents would be split into overlapping passages.
2. **Embeddings:** `all-MiniLM-L6-v2` from sentence-transformers turns each chunk into a 384-number vector that captures its meaning.
3. **Vector index:** the vectors are normalized and stored in a FAISS `IndexFlatIP`, so the inner product is cosine similarity.
4. **Keyword search:** BM25 over lowercase words, without stemming.
5. **Hybrid:** reciprocal rank fusion (RRF) of the top 10 from each search.
6. **Evaluation:** each test question names the FAQ that should answer it (`data/eval.json`).

## Run it

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python test_demo.py
.venv/bin/python demo.py --eval
.venv/bin/python demo.py "I quit vaping last year. Can I get cheaper rates?"
```

The first run downloads the embedding model (about 90 MB). You need [uv](https://docs.astral.sh/uv/); on Windows use `.venv\Scripts\python`. The Hugging Face warning about unauthenticated requests is harmless.

## Notes

- The FAQs are general information written for this demo. They are not advice and are not copied from any company.
- 28 questions is a small test set, so read the numbers as a direction rather than a benchmark.
- Semantic search can miss the one word that decides a question. "Lifelong coverage with guaranteed savings" should find whole life, but semantic and hybrid search rank universal life first and whole life third.
- Next steps: re-rank the top results with a cross-encoder, store vectors in pgvector for a real app, and test with real customer questions.
- Built with Claude Code.
