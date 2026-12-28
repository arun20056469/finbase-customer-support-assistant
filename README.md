# FinBase AI Customer Support Assistant (RAG)

A production-style, grounded Retrieval-Augmented Generation assistant for FinBase financial customer support, built on six official FinBase policy PDFs (effective **October 1, 2026**). Every answer is backed by verifiable document, section, page and clause references; unsupported questions receive an explicit abstention.

![Architecture](architecture.png)

---

## 1. Problem Statement
FinTech support answers must be exact: rates, fees, timelines and eligibility conditions cannot be guessed from a language model's pretrained knowledge. This project implements `Customer question → Retrieval → Context → LLM → Grounded Answer`, where the only source of financial facts is the supplied six-document knowledge base.

## 2. Project Overview
Offline ingestion converts six policies into a persistent, hash-versioned Chroma vector index with section/page/clause metadata. At runtime the API performs hybrid (semantic + BM25) retrieval, applies a relevance gate, generates a grounded answer with a low-temperature LLM, and constructs citations exclusively from retrieved metadata.

## 3. Features
- Six PDFs indexed with page, section, clause, FAQ ID, document code and effective-date metadata
- Table-aware extraction (header/value pairs) and â‚¹ glyph repair
- Section-aware chunking with overlap and deduplication
- Hybrid retrieval: Chroma cosine similarity + BM25 with reciprocal-rank fusion and soft category boosting
- Relevance threshold and insufficient-context abstention
- Grounded prompting, numerical fidelity check, prompt-injection hardening
- Backend-constructed source citations with expandable excerpts in the UI
- Conversation memory with follow-up query rewriting
- Evaluation suite (32 questions), configuration grid and in-app evaluation dashboard
- Structured JSON logging, request IDs, rate limiting, CORS allowlist, health/readiness, Docker and CI

## 4. Technology Stack
| Layer | Technology | Rationale |
|---|---|---|
| Backend | Python 3.11, FastAPI, Pydantic v2 | Typed API, automatic `/docs`, fast async HTTP |
| PDF parsing | PyMuPDF (`find_tables`) | Accurate page/block/table extraction |
| Chunking | `langchain-text-splitters` | Section-aware recursive splitting |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via ONNX (`fastembed`) | 384-dim semantic vectors, ~90 MB, fast cold start; `sentence-transformers` runtime also supported |
| Vector DB | ChromaDB (PersistentClient, cosine) | Lightweight persistent local vector store with metadata filtering |
| Lexical search | `rank-bm25` | Catches exact policy codes, amounts and error codes |
| LLM | Google Gemini (`google-genai`) or any OpenAI-compatible endpoint | Grounded generation; key kept server-side |
| Frontend | React 18 + Vite | Responsive support UI with source cards and evaluation dashboard |
| Tests / CI | Pytest, GitHub Actions | Automated pipeline + frontend build verification |
| Deployment | Docker image on Render free web service (single URL) | Serves API + built React app with health checks |

## 5. System Architecture
See [`architecture.png`](architecture.png) and [`docs/architecture.mmd`](docs/architecture.mmd).

**Ingestion (offline / on startup when index is missing):** PDFs → PyMuPDF extraction (text blocks outside table rects + structured `Table row — Header: value ; …`) → cleaning → section-aware chunking → ONNX embeddings → ChromaDB, tracked by SHA-256 manifest so unchanged PDFs are not re-embedded.

**Query (per request):** React UI → `POST /api/chat` → session history & follow-up rewriting → query embedding → hybrid retrieval → relevance gate → grounded LLM → numerical check → metadata-derived citations → JSON response.

## 6. RAG Pipeline Explanation
See `backend/app/services/`:
`document_loader.py` → `preprocessing.py` → `chunking.py` → `embeddings.py` → `vector_store.py` → `retriever.py` → `llm_service.py`.

## 7. Dataset Description
| File | Category | Domain |
|---|---|---|
| `sample_1.pdf` | `fixed_deposits_wealth` | FD tenures/rates, senior citizen advantage, premature withdrawal, TDS, wealth products |
| `sample_2.pdf` | `payments_upi` | UPI limits, 24-hour cooling period, failed-transaction TAT & compensation, error codes |
| `sample_3.pdf` | `credit_cards` | Neo/Luxe/Metal tiers, fees, cashback, APR, billing & grace period |
| `sample_4.pdf` | `savings_banking` | Zero-balance account, tiered interest slabs, transfer & ATM charges |
| `sample_5.pdf` | `personal_loans` | Eligibility, CIBIL slabs, APR, processing fee, prepayment & foreclosure |
| `sample_6.pdf` | `kyc_security` | KYC tiers, OVD documents, Video KYC, fraud liability & reporting |

## 8. Document Preprocessing
- Repairs the PDF's `â‚¹` glyph that extracts as `I` (e.g. `I1,000` → `â‚¹1,000`) without altering amounts.
- Strips ToC bullet links, repeated page headers, page numbers and renderer warnings; removes `**` markdown artifacts.
- Joins soft line wraps only when a line is not a heading/bullet/table row, preserving headings, percentages, `T+2 business days`, `18% GST` and Indian-formatted numbers.
- Deduplicates identical chunks within a document while keeping distinct clause codes and applicability conditions.

## 9. Chunking Strategy
Section-aware splitting: each page is split at `Section N:` and `QNNN:` boundaries; each section is split with `RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120, separators=["\n\n", "\n", ". ", " ; ", " ", ""])`. The section heading is prepended to every chunk so context survives splitting, and each chunk carries `source`, `category`, `page`, `section`, `document_code`, optional `clause` / `faq_id`, and `effective_date`.

## 10. Embedding Model
`sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, L2-normalised), executed through `fastembed`'s ONNX runtime by default for a compact deployment image. The **same model** is used for document and query embeddings; the model name and config are recorded in the index manifest. Set `EMBEDDING_BACKEND=sentence-transformers` to use the PyTorch implementation instead.

## 11. Vector Database
ChromaDB `PersistentClient` at `VECTOR_DB_PATH`, cosine distance (`hnsw:space=cosine`), one collection `finbase_knowledge`. `index_manifest.json` stores PDF SHA-256 hashes and chunking/embedding config; startup re-indexes only changed PDFs, and `POST /api/reindex` forces a clean rebuild. On ephemeral free-tier disks the index rebuilds automatically from the six bundled PDFs in seconds.

## 12. Retrieval Strategy
1. Embed the (possibly rewritten) query and fetch `retrieval_pool_size` (24) nearest chunks from Chroma.
2. Score all chunks with BM25 over financial tokens (`â‚¹1,00,000`, `3.49%`, `T+2`, codes) and fuse with reciprocal-rank fusion (`hybrid_alpha=0.65`).
3. Apply a 1.25Ã— soft boost to chunks matching the keyword-detected product category (never hard-filters ambiguous or cross-document questions).
4. Optional CrossEncoder reranking (`USE_RERANKER=true`).
5. Drop candidates below `RELEVANCE_THRESHOLD` (cosine similarity); if nothing passes, return an empty context and abstain.

## 13. LLM and Prompt Strategy
Default `gemini-2.5-flash` at `temperature=0.0` via `google-genai`. The grounded system prompt treats both context and customer question strictly as data (prompt-injection defence), forbids outside knowledge and invented figures, requires exact preservation of values/conditions, requires inline `[n]` citations, and mandates a fixed abstention string when unsupported. A `check_numerical_grounding` guard compares all numbers in the answer against the retrieved context and flags/cautions any unsupported figure. Citations are **built by the backend** from actual retrieved metadata — the LLM cannot invent a source. When `LLM_API_KEY` is absent, an explicitly labelled extractive-fallback mode returns verbatim retrieved sentences with citations so local development and tests remain functional without an LLM key.

## 14. API Documentation
Interactive Swagger UI at `/docs`; OpenAPI JSON at `/openapi.json`.

| Method | Path | Description |
|---|---|---|
| GET | `/` | Service status |
| GET | `/health` | Index size, indexed documents, embedding model, LLM configuration |
| POST | `/api/chat` | Grounded answer with sources; body `{question, conversation_id?, category?, top_k?}` |
| GET | `/api/conversations/{id}` | Session history |
| DELETE | `/api/conversations/{id}` | Clear session |
| GET | `/api/categories` | Product categories |
| GET | `/api/evaluation` | Measured evaluation report |
| POST | `/api/reindex` | Force vector-index rebuild |

Example request/response:
```json
POST /api/chat
{"question": "What is the foreclosure charge if I close my personal loan within 18 months?"}
```
```json
{
  "answer": "According to FinBase Personal Loan Policy Section 4.2 / Section 6.2, closing before 24 months attracts 3% of the outstanding principal plus 18% GST. [1]",
  "sources": [{"document": "sample_5.pdf", "section": "Section 6.2: Foreclosure Charges & Rules", "page": 6, "clause": "PL-REG-071", "score": 0.61}],
  "grounded": true,
  "confidence": 0.61,
  "conversation_id": "conv_...",
  "latency_ms": 214
}
```

## 15. Installation Instructions
```bash
python -m venv backend/venv
# Windows: backend\venv\Scripts\activate  |  macOS/Linux: source backend/venv/bin/activate
pip install -r backend/requirements.txt           # add -r backend/requirements-eval.txt for PyTorch/CrossEncoder
cd frontend && npm install
```

## 16. Environment Variables
Copy `backend/.env.example` to `backend/.env` (git-ignored) and set:

| Variable | Description | Default |
|---|---|---|
| `LLM_PROVIDER` | `gemini`, `groq`, `openai`, `openrouter`, `compatible` | `gemini` |
| `LLM_API_KEY` | Server-side LLM API key | *(empty → extractive fallback)* |
| `LLM_MODEL` | Model name | `gemini-2.5-flash` |
| `LLM_BASE_URL` | OpenAI-compatible base URL (non-Gemini) | Groq endpoint |
| `EMBEDDING_MODEL` | Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| `EMBEDDING_BACKEND` | `fastembed` or `sentence-transformers` | `fastembed` |
| `VECTOR_DB_PATH` | Persistent Chroma directory | `./vector_store` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Chunking parameters | `700` / `120` |
| `TOP_K` / `RELEVANCE_THRESHOLD` | Retrieval controls | `4` / `0.35` |
| `USE_HYBRID_SEARCH` / `HYBRID_ALPHA` | Hybrid fusion | `true` / `0.65` |
| `USE_RERANKER` | CrossEncoder reranking | `false` |
| `FRONTEND_URL` / `CORS_ORIGINS` | Allowed CORS origins | `http://localhost:5173` |
| `APP_ENV` / `LOG_LEVEL` | Runtime environment & logging | `development` / `INFO` |

## 17. Running the Backend
```bash
cd backend
uvicorn app.main:app --reload --port 8000
```
Open http://127.0.0.1:8000/docs. First startup indexes the six PDFs and downloads the ONNX embedding model once.

## 18. Running the Frontend
```bash
cd frontend
npm run dev
```
Open http://localhost:5173. Vite proxies `/api` and `/health` to `127.0.0.1:8000` in development; set `VITE_API_BASE_URL` for separate deployments.

## 19. Evaluation Methodology
`backend/app/evaluation/test_questions.json` contains **32 questions**: direct factual, numerical, conditional, comparison, multi-condition, paraphrased, cross-document, 3 unanswerable and 1 prompt-injection attempt, each with an expected answer, source PDF, section and required facts.

`python -m app.evaluation.evaluate --mode both` produces:
- **Retrieval metrics:** Precision@K (fraction of retrieved chunks from the expected PDF), Source Recall@K, MRR (reciprocal rank of first expected-source chunk), Source/Section Hit Rate, and Abstention Rate on unanswerable questions.
- **Answer metrics:** answer correctness (required facts + grounded flag), groundedness, citation accuracy, hallucination rate and average latency.

Configurations compared: chunk size 500/700/1000, overlap 100/120/150, top-k 3/4/5, vector-only vs hybrid, and relevance thresholds 0.25/0.35/0.45.

## 20. Evaluation Results
Full measured output: [`backend/app/evaluation/RESULTS.md`](backend/app/evaluation/RESULTS.md), `results.json`, and `answer_results.json`. Also visible in the app's **Evaluation** tab.

<!-- EVAL_RESULTS_START -->
_(Populated after running the evaluation suite.)_
<!-- EVAL_RESULTS_END -->

## 21. Deployment URL
<!-- DEPLOY_URL_START -->
**GitHub repository:** https://github.com/arun20056469/finbase-customer-support-assistant  
**Live API:** https://finbase-rag-assistant-9gsd.onrender.com  
**Interactive API docs:** https://finbase-rag-assistant-9gsd.onrender.com/docs  
**Health:** https://finbase-rag-assistant-9gsd.onrender.com/health
<!-- DEPLOY_URL_END -->

The current Render service exposes the API and Swagger docs. The React chat UI is available locally using the setup instructions above; `render.yaml` describes the intended single-service Docker deployment that serves both. A narrated walkthrough using the local React UI and the live Render API is included as [`demo_video.mp4`](demo_video.mp4).

The walkthrough covers a fixed-deposit answer, a conversation follow-up, failed UPI reversal, personal-loan foreclosure, Video KYC requirements, an unsupported product question, prompt-injection rejection, and the evaluation dashboard. The live API smoke run passed all six direct-answer/abstention scenarios; the follow-up returned HTTP 200 and rewrote the query to include the fixed-deposit context.

Deploy with Docker on any free Python/container host:
```bash
docker build -t finbase-rag .
docker run -p 8000:8000 -e LLM_API_KEY=... finbase-rag
```
`render.yaml` provides a one-click Render Blueprint (Docker runtime, `/health` check, single public URL serving API + React UI).

## 22. Limitations
- Free-tier hosting (Render) sleeps after inactivity; the first request after wake-up can take 30–60 s while the container and ONNX model start.
- Exact-chunk recall is approximated by source-level labels in the automated retrieval metrics; a human-labelled chunk ground truth would strengthen Recall@K.
- Conversation memory is in-memory with TTL (sufficient for a single-process deployment; Redis/Postgres would be needed for multi-replica scale).
- When no LLM key is configured, the extractive fallback quotes retrieved sentences rather than synthesising an answer.

## 23. Future Improvements
- Persistent conversation store (Redis/Postgres) and per-user auth/rate-limit quotas
- Reranker enabled after latency benchmarking on the target host
- LLM-as-judge groundedness scoring alongside the answer-key rubric
- Scheduled policy-diff ingestion when revised PDFs are issued
- Evaluation dashboard trends across deployments and streaming SSE responses

## 24. Repository Structure
```
finbase-customer-support-assistant/
â”œâ”€â”€ architecture.png                 # System architecture diagram
â”œâ”€â”€ Dockerfile / docker-compose.yml / render.yaml
â”œâ”€â”€ backend/
â”‚   â”œâ”€â”€ app/{main.py,config.py,routes/,services/,schemas/,evaluation/,utils/}
â”‚   â”œâ”€â”€ data/sample_1..6.pdf
â”‚   â”œâ”€â”€ tests/test_pipeline.py
â”‚   â”œâ”€â”€ requirements.txt / requirements-eval.txt / .env.example
â”œâ”€â”€ frontend/
â”‚   â”œâ”€â”€ src/{App.jsx,components/,pages/,services/,styles/}
â”‚   â””â”€â”€ package.json
â”œâ”€â”€ scripts/generate_architecture.py
â”œâ”€â”€ .github/workflows/ci.yml
â””â”€â”€ README.md
```

