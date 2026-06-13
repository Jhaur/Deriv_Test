# NovaPay RAG API Service

A simple Retrieval-Augmented Generation (RAG) service that answers questions from a local document set using semantic embeddings for retrieval and extractive answering. No external LLM APIs required — everything runs locally.

## Setup

```bash
pip install -r requirements.txt
```

Note: On first run, the `sentence-transformers` library will download the `all-MiniLM-L6-v2` model (~80MB). This happens once and is cached locally.

## Running the Server

```bash
uvicorn main:app --port 8000
```

## API Endpoints

### POST /index

Reads all `.txt` files from the `docs/` folder, chunks them, and builds an in-memory semantic embedding index.

```bash
curl -X POST http://localhost:8000/index
```

Response:
```json
{
  "status": "indexed",
  "num_documents": 3,
  "num_chunks": 15
}
```

### POST /ask

Ask a question against the indexed documents.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How much does the Pro plan cost?"}'
```

Response:
```json
{
  "answer": "Costs $9.99 per month. ...",
  "sources": [
    {"source": "pricing.txt", "chunk_id": 2, "score": 0.72}
  ],
  "confidence": "answered_from_docs"
}
```

When no relevant information is found:
```json
{
  "answer": "I don't have enough information in the indexed documents to answer this question.",
  "sources": [],
  "confidence": "insufficient_context"
}
```

## Running Validation Tests

```bash
# Terminal 1: Start the server
uvicorn main:app --port 8000

# Terminal 2: Run validation
python validate.py
```

The script loads test cases from `ground_truth.json`, calls the API for each question, and validates that answers contain expected keywords, reference correct source documents, and return the appropriate confidence level.

## Project Structure

```
├── main.py              # FastAPI application with /index and /ask endpoints
├── validate.py          # Automated validation script
├── ground_truth.json    # Test cases with expected outputs
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── docs/                # Source documents (knowledge base)
│   ├── pricing.txt
│   ├── refund_policy.txt
│   └── security.txt
└── kb/                  # Extended knowledge base (additional samples)
    ├── pricing.txt
    ├── refund_policy.txt
    ├── security.txt
    ├── supported_regions.txt
    └── account_limits.txt
```

## Design Decisions and Tradeoffs

**Retrieval: Semantic embeddings (sentence-transformers) over TF-IDF**
- Chose `all-MiniLM-L6-v2` for semantic understanding of questions
- Handles paraphrased questions naturally (e.g., "password wrong 5 times" matches "failed login attempts")
- Tradeoff: Requires ~80MB model download vs zero-dependency TF-IDF

**Answer generation: Extractive**
- Ranks individual sentences from retrieved chunks by semantic similarity to the question
- Returns top sentences as the answer — always grounded in source text, no hallucination
- Tradeoff: Answers can be fragmented vs. a generative LLM producing fluent prose

**Confidence detection: Similarity threshold (0.35)**
- If the top retrieved chunk scores below the threshold, returns `"insufficient_context"`
- Tradeoff: Semantic models produce higher baseline similarities for in-domain text, making it harder to distinguish "relevant" from "partially related". A production system would use a trained classifier.

**Chunking: Paragraph-based with size limits**
- Splits on double newlines, merges small paragraphs, splits large ones by sentence
- Keeps chunks semantically coherent while maintaining consistent size

## What I Would Improve With More Time

1. **Hybrid retrieval** — combine TF-IDF keyword matching with dense embeddings (BM25 + semantic) for best of both worlds
2. **Cross-encoder reranking** — use a cross-encoder model to rerank the top-K chunks for higher precision
3. **Better confidence detection** — train a small classifier on (question, top_score, score_distribution) to predict answerable vs. not
4. **Generative answer synthesis** — use a small local LLM (Phi-3, TinyLlama) to compose fluent answers from retrieved chunks
5. **Persistent index** — save embeddings to disk (e.g., FAISS) so re-indexing isn't needed on server restart
6. **Chunk overlap sliding window** — overlapping chunks to avoid losing context at boundaries
7. **Source highlighting** — return the exact sentences used in the answer with their positions in the source document
