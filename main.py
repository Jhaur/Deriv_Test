"""
NovaPay RAG API Service

A retrieval-augmented generation service that answers questions from a local
document set using semantic embeddings (sentence-transformers) for retrieval
and extractive sentence ranking for answer generation.

No external LLM APIs are used. Everything runs locally.
"""

import os
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = FastAPI(title="NovaPay RAG Service", version="1.0.0")

# ---------------------------------------------------------------------------
# In-memory index store
# ---------------------------------------------------------------------------

index_store = {
    "is_indexed": False,
    "chunks": [],           # list of {"text": ..., "source": ..., "chunk_id": ...}
    "embeddings": None,     # numpy array of chunk embeddings
    "model": None,          # sentence-transformers model
}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DOCS_FOLDER = os.environ.get("DOCS_FOLDER", "docs")
CHUNK_SIZE = 300            # approximate characters per chunk
TOP_K = 3                   # number of chunks to retrieve
SIMILARITY_THRESHOLD = 0.35 # minimum cosine similarity to consider relevant
MODEL_NAME = "all-MiniLM-L6-v2"  # lightweight embedding model (~80MB)

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def load_documents(folder: str) -> list[dict]:
    """Load all .txt files from the specified folder."""
    docs = []
    folder_path = Path(folder)
    if not folder_path.exists():
        return docs
    for filepath in sorted(folder_path.glob("*.txt")):
        text = filepath.read_text(encoding="utf-8")
        docs.append({"filename": filepath.name, "text": text})
    return docs


def chunk_text(text: str, source: str, chunk_size: int = CHUNK_SIZE) -> list[dict]:
    """
    Split text into chunks by paragraphs, merging small paragraphs
    and splitting large ones to stay near the target chunk size.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        if len(current_chunk) + len(para) < chunk_size:
            current_chunk = (current_chunk + "\n\n" + para).strip()
        else:
            if current_chunk:
                chunks.append(current_chunk)
            if len(para) > chunk_size:
                # Split large paragraphs by sentences
                sentences = re.split(r'(?<=[.!?])\s+', para)
                sub_chunk = ""
                for sentence in sentences:
                    if len(sub_chunk) + len(sentence) < chunk_size:
                        sub_chunk = (sub_chunk + " " + sentence).strip()
                    else:
                        if sub_chunk:
                            chunks.append(sub_chunk)
                        sub_chunk = sentence
                current_chunk = sub_chunk if sub_chunk else ""
            else:
                current_chunk = para

    if current_chunk:
        chunks.append(current_chunk)

    return [{"text": c, "source": source} for c in chunks]


def extract_answer(question: str, chunks: list[dict], model) -> str:
    """
    Extractive answer generation: rank individual sentences from the
    retrieved chunks by semantic similarity to the question, then
    combine the top sentences into a concise answer.
    """
    # Collect sentences from the retrieved chunks
    all_sentences = []
    for chunk in chunks:
        lines = chunk["text"].split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("-") or line.startswith("•"):
                if len(line) > 10:
                    all_sentences.append(line)
            else:
                sentences = re.split(r'(?<=[.!?])\s+', line)
                for s in sentences:
                    s = s.strip()
                    if len(s) > 10:
                        all_sentences.append(s)

    if not all_sentences:
        return "No relevant information found in the documents."

    # Rank sentences by semantic similarity to the question
    q_emb = model.encode([question])
    s_embs = model.encode(all_sentences)
    scores = cosine_similarity(q_emb, s_embs).flatten()

    # Take top 3-5 sentences
    top_indices = np.argsort(scores)[::-1][:5]
    top_sentences = [all_sentences[i] for i in top_indices if scores[i] > 0.2]

    if not top_sentences:
        if chunks:
            return chunks[0]["text"][:500]
        return "No relevant information found in the documents."

    return " ".join(top_sentences)


# ---------------------------------------------------------------------------
# Request/Response models
# ---------------------------------------------------------------------------


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]
    confidence: str


class IndexResponse(BaseModel):
    status: str
    num_documents: int
    num_chunks: int


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------


@app.post("/index", response_model=IndexResponse)
def index_documents():
    """
    Reads all .txt files from the docs/ folder, splits them into chunks,
    encodes chunks as dense embeddings, and stores them in memory.
    """
    docs = load_documents(DOCS_FOLDER)

    if not docs:
        raise HTTPException(
            status_code=400,
            detail=f"No .txt documents found in '{DOCS_FOLDER}/' folder."
        )

    # Chunk all documents
    all_chunks = []
    for doc in docs:
        doc_chunks = chunk_text(doc["text"], source=doc["filename"])
        all_chunks.extend(doc_chunks)

    for i, chunk in enumerate(all_chunks):
        chunk["chunk_id"] = i

    # Load model and encode chunks
    model = SentenceTransformer(MODEL_NAME)
    texts = [chunk["text"] for chunk in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=False)

    # Store in memory
    index_store["is_indexed"] = True
    index_store["chunks"] = all_chunks
    index_store["embeddings"] = np.array(embeddings)
    index_store["model"] = model

    return IndexResponse(
        status="indexed",
        num_documents=len(docs),
        num_chunks=len(all_chunks),
    )


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    """
    Retrieves the most relevant chunks for a question using semantic
    similarity and produces an extractive answer from the content.
    """
    if not index_store["is_indexed"]:
        raise HTTPException(
            status_code=400,
            detail="Documents have not been indexed yet. Call POST /index first."
        )

    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    model = index_store["model"]
    embeddings = index_store["embeddings"]
    chunks = index_store["chunks"]

    # Encode question and compute semantic similarities
    q_embedding = model.encode([question])
    similarities = cosine_similarity(q_embedding, embeddings).flatten()

    # Get top-K chunks
    top_indices = np.argsort(similarities)[::-1][:TOP_K]
    top_chunks = []
    for idx in top_indices:
        score = float(similarities[idx])
        if score > 0:
            top_chunks.append({
                "chunk_id": chunks[idx]["chunk_id"],
                "source": chunks[idx]["source"],
                "text": chunks[idx]["text"],
                "score": round(score, 4),
            })

    # Confidence check: is the top score above the semantic threshold?
    max_score = float(similarities[top_indices[0]]) if len(top_indices) > 0 else 0.0

    if max_score < SIMILARITY_THRESHOLD:
        return AskResponse(
            answer="I don't have enough information in the indexed documents to answer this question.",
            sources=[],
            confidence="insufficient_context",
        )

    # Generate extractive answer
    answer = extract_answer(question, top_chunks, model)

    return AskResponse(
        answer=answer,
        sources=[
            {"source": c["source"], "chunk_id": c["chunk_id"], "score": c["score"]}
            for c in top_chunks
        ],
        confidence="answered_from_docs",
    )
