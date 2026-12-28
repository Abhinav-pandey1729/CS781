Q2_OPTION: A

## Chunking
The DOAA corpus is scraped from the live site (15 HTML pages + 41 PDFs, ~1.1M characters) and split into
fixed-size, non-overlapping 2048-character chunks (`chunk_text`), giving ~537 chunks. Each chunk keeps no
metadata in this simple version; retrieval is pure cosine similarity.

## Retrieval
Embeddings: `BAAI/bge-small-en-v1.5` (384-d), L2-normalised, searched with FAISS `IndexFlatIP`, so the inner
product equals cosine similarity. The RAG pipeline and the LLM-as-a-judge evaluation retrieve top-2 chunks;
the agent tools (`search_doaa_knowledge`, `lookup_thesis_procedure`, `lookup_schedule`) retrieve top-3, and the
thesis/schedule tools first restrict the candidate set by domain keywords. No re-ranking or query expansion.

## Notes
- Written answers to the LLM declaration and Parts 1-4 (Q1-Q16) are appended as a clearly labelled section at
  the end of the notebook; no existing markdown/question cell was modified.
- The human judgement scores in the agreement cell are placeholders: replace them with your own 1-5 scores
  after reading the generated RAG answers (the assignment forbids copying the judge's scores).
