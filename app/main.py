import os
import uuid
from io import BytesIO
from pathlib import Path

import chromadb
from fastapi import FastAPI, UploadFile, File, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

app = FastAPI(title="Advanced RAG Enterprise", version="1.0.0")
embedder = SentenceTransformer(os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
client = chromadb.PersistentClient(path=os.getenv("CHROMA_PATH", "./.chroma"))
collection = client.get_or_create_collection("enterprise_docs")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    top_k: int = Field(default=6, ge=1, le=20)


def chunk_text(text: str) -> list[str]:
    text = " ".join(text.split())
    if CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP
    return chunks


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or "document.txt"
    raw = await file.read()
    extension = Path(filename).suffix.lower()
    try:
        if extension == ".pdf":
            text = "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(raw)).pages)
        elif extension in {".txt", ".md"}:
            text = raw.decode("utf-8")
        else:
            raise HTTPException(status_code=415, detail="Supported formats: PDF, TXT, MD")

        chunks = chunk_text(text)
        if not chunks:
            raise HTTPException(status_code=400, detail="No text could be extracted")
        document_id = str(uuid.uuid4())
        ids = [f"{document_id}:{i}" for i in range(len(chunks))]
        embeddings = embedder.encode(chunks, normalize_embeddings=True).tolist()
        metadata = [{"document_id": document_id, "filename": filename} for _ in chunks]
        collection.add(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadata)
        return {"document_id": document_id, "chunks": len(chunks)}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/chat")
def chat(request: ChatRequest):
    rows = collection.get(include=["documents", "metadatas"])
    if not rows["ids"]:
        return {"answer": "No documents indexed yet.", "sources": []}

    query_embedding = embedder.encode([request.question], normalize_embeddings=True).tolist()
    dense = collection.query(
        query_embeddings=query_embedding,
        n_results=min(len(rows["ids"]), request.top_k * 3),
    )
    fused_scores = {}
    for rank, chunk_id in enumerate(dense["ids"][0], 1):
        fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1 / (60 + rank)

    lexical = BM25Okapi([document.lower().split() for document in rows["documents"]])
    lexical_scores = lexical.get_scores(request.question.lower().split())
    lexical_order = sorted(
        range(len(lexical_scores)), key=lambda idx: lexical_scores[idx], reverse=True
    )[: request.top_k * 3]
    for rank, idx in enumerate(lexical_order, 1):
        chunk_id = rows["ids"][idx]
        fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1 / (60 + rank)

    lookup = {
        chunk_id: (document, metadata)
        for chunk_id, document, metadata in zip(rows["ids"], rows["documents"], rows["metadatas"])
    }
    selected = sorted(fused_scores, key=fused_scores.get, reverse=True)[: request.top_k]
    sources = [
        {
            "chunk_id": chunk_id,
            "filename": lookup[chunk_id][1]["filename"],
            "text": lookup[chunk_id][0],
            "score": fused_scores[chunk_id],
        }
        for chunk_id in selected
    ]
    context = "\n\n".join(f"[{i + 1}] {source['text']}" for i, source in enumerate(sources))
    answer = "Retrieved excerpts (set OPENAI_API_KEY for synthesized answers):\n" + context

    if os.getenv("OPENAI_API_KEY"):
        completion = OpenAI().chat.completions.create(
            model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": "Answer only from the supplied context. State when information is missing. Cite claims as [1], [2], etc.",
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {request.question}",
                },
            ],
        )
        answer = completion.choices[0].message.content or ""
    return {"answer": answer, "sources": sources}
