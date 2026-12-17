# Advanced RAG – Enterprise Document Intelligence

A FastAPI document-question-answering starter. It includes PDF/TXT/Markdown ingestion, overlapping chunking, SentenceTransformers embeddings, Chroma persistence, BM25 + dense retrieval fusion, source citations, and optional OpenAI answer synthesis.

## Run locally
```bash
cp .env.example .env
pip install -r requirements.txt
uvicorn app.main:app --reload
```
API docs: http://localhost:8000/docs

## API
- `POST /documents/upload`: upload PDF, TXT, or Markdown.
- `POST /chat`: ask a question and receive an answer plus source chunks.
- `GET /health`: health check.

## Architecture
```mermaid
flowchart LR
 A[PDF / TXT / MD] --> B[Extract and chunk]
 B --> C[Embeddings] --> D[(Chroma)]
 B --> E[BM25]
 Q[Question] --> F[Hybrid retrieval]
 D --> F
 E --> F
 F --> G[Optional LLM synthesis]
 G --> H[Answer and citations]
```

Without `OPENAI_API_KEY`, the app returns retrieved excerpts instead of fabricating an answer. Before production use, add authentication, tenant isolation, async ingestion, monitoring, and a retrieval evaluation suite.
