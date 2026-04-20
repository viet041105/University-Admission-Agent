<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" />
  <img src="https://img.shields.io/badge/FAISS-0467DF?style=for-the-badge&logo=meta&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" />
</p>

<h1 align="center">🎓 CMC University Admission Agent</h1>

<p align="center">
  <strong>AI-powered university admission counseling chatbot built with RAG, Agent Tools, and Memory</strong>
</p>

<p align="center">
  An intelligent, production-ready chatbot system that answers prospective students' questions about university admission — powered by Retrieval-Augmented Generation (RAG), a suite of 7 specialized Agent Tools, and a persistent multi-layer memory system. All responses are grounded in official admission documents with full source citations.
</p>

---

## ✨ Highlights

| Feature | Description |
|---|---|
| 🔍 **Hybrid RAG** | FAISS dense search + BM25 sparse search with Reciprocal Rank Fusion |
| 🧠 **Agent with 7 Tools** | OCR, Search, Compare Programs, Admission Calculator, Scholarship, Schedule, Program List |
| 📊 **Table-Aware Chunking** | Intelligent document chunking that preserves table integrity — never splits tabular data |
| 🗂️ **Parent-Child Retrieval** | Retrieves precise child chunks, but provides full parent context to the LLM |
| 🔄 **Cross-Encoder Reranking** | Multilingual reranker for Vietnamese — significantly improves answer relevance |
| 💾 **3-Layer Memory** | Short-term (session), Profile (auto-detected), Episodic (cross-session) — all backed by SQLite |
| 📸 **OCR Pipeline** | Extract text from academic transcripts and documents via PaddleOCR |
| ⚡ **Streaming Responses** | Real-time token-by-token response streaming via SSE |
| 📎 **Source Citations** | Every answer includes verifiable citations (file, page, admission cycle) |
| 🖥️ **Dual Frontend** | Streamlit UI for rapid prototyping + standalone HTML/CSS/JS frontend |

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                        CLIENT LAYER                                  │
│  ┌─────────────────┐     ┌──────────────────────────────────────┐   │
│  │  Streamlit UI   │     │  Static Frontend (HTML/CSS/JS)       │   │
│  │  (app.py)       │     │  (frontend/)                         │   │
│  └────────┬────────┘     └──────────────────┬───────────────────┘   │
│           │                                  │                       │
│           ▼                                  ▼                       │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                    FastAPI Backend (api.py)                   │   │
│  │  POST /chat • POST /chat/stream • GET /status • POST /ingest │   │
│  └──────────────────────────┬───────────────────────────────────┘   │
└─────────────────────────────┼───────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────────┐
│                     ORCHESTRATION LAYER                               │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │             ChatbotEngine (src/engine/chatbot.py)            │   │
│  │  • Intent Detection → Tool Routing → RAG Pipeline → LLM     │   │
│  └──┬──────────┬──────────────┬──────────────┬──────────────┬───┘   │
│     │          │              │              │              │        │
│     ▼          ▼              ▼              ▼              ▼        │
│  ┌──────┐  ┌──────┐    ┌──────────┐   ┌──────────┐  ┌──────────┐  │
│  │Memory│  │ RAG  │    │  Agent   │   │   LLM    │  │   OCR    │  │
│  │System│  │Engine│    │  Tools   │   │  Chain   │  │ Pipeline │  │
│  └──────┘  └──────┘    └──────────┘   └──────────┘  └──────────┘  │
└──────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────┐
│                       DATA / INDEX LAYER                             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────────────────┐  │
│  │ FAISS    │  │  BM25    │  │ Parent   │  │ SQLite Memory DB   │  │
│  │ Index    │  │  Index   │  │ Store    │  │ (profile/episodic) │  │
│  └──────────┘  └──────────┘  └──────────┘  └────────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
cmc-admission-agent/
│
├── api.py                      # FastAPI backend — RESTful API + SSE streaming
├── app.py                      # Streamlit UI — interactive chat interface
├── config.py                   # Centralized configuration (paths, models, hyperparams)
├── ingest.py                   # CLI entry point for document ingestion
├── requirements.txt            # Python dependencies
│
├── src/
│   ├── engine/
│   │   └── chatbot.py          # Core orchestrator — connects RAG + Agent + Memory
│   │
│   ├── rag/                    # Retrieval-Augmented Generation pipeline
│   │   ├── doc_loader.py       # Load PDF/TXT files from data/ directory
│   │   ├── doc_parser.py       # Layout-aware PDF parsing (pdfplumber + PyMuPDF)
│   │   ├── chunker.py          # Table-aware parent-child chunking with metadata
│   │   ├── indexer.py          # FAISS vector index + BM25 index builder
│   │   ├── retriever.py        # Hybrid retrieval + reranking + parent fetch
│   │   └── ingest.py           # Ingestion pipeline orchestrator
│   │
│   ├── llm/                    # LLM integration
│   │   ├── llm_chain.py        # OpenRouter API calls (sync + streaming)
│   │   ├── prompt_templates.py # Structured prompt templates with citations
│   │   └── response_builder.py # Response formatting + citation extraction
│   │
│   ├── memory/                 # Persistent memory system
│   │   └── memory.py           # 3-layer memory manager (SQLite backend)
│   │
│   ├── mcp/                    # Model Context Protocol (MCP) integration
│   │   ├── server.py           # MCP server entrypoint (STDIO transport)
│   │   ├── mcp_tools.py        # 7 registered MCP tool definitions
│   │   └── mcp_client.py       # MCP client for tool invocation
│   │
│   └── ocr/                    # OCR processing pipeline
│       ├── ocr.py              # PaddleOCR engine wrapper
│       ├── ocr_tool.py         # High-level OCR tool interface
│       ├── preprocess.py       # Image preprocessing (deskew, denoise, binarize)
│       ├── postprocess.py      # Score parsing and structured data extraction
│       └── table.py            # PPStructure table detection engine
│
├── frontend/                   # Standalone web frontend
│   ├── index.html              # Chat interface markup
│   ├── style.css               # UI styling (glassmorphism, dark theme)
│   └── app.js                  # Chat logic, SSE streaming, API integration
│
├── workers/
│   └── ocr_worker.py           # Subprocess OCR worker (isolated execution)
│
├── data/                       # 📂 Place admission PDF/TXT documents here
├── index/                      # 📂 Generated FAISS + BM25 indexes (auto-created)
└── memory/                     # 📂 SQLite database for persistent memory
```

---

## 🚀 Getting Started

### Prerequisites

- **Python** 3.10 or higher
- **CUDA 11.8+** (optional — for GPU-accelerated OCR via PaddlePaddle)
- An **OpenRouter API key** (or any OpenAI-compatible LLM provider)

### 1. Clone & Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/cmc-admission-agent.git
cd cmc-admission-agent

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure

Edit `config.py` to set your API key and model preferences:

```python
# LLM Configuration
OPENROUTER_API_KEY = "sk-or-v1-your-api-key-here"
LLM_MODEL = "nvidia/llama-3.1-nemotron-70b-instruct"

# Embedding (runs locally — no API key needed)
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

# Reranker (runs locally)
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
```

> [!TIP]
> Consider using a `.env` file with `python-dotenv` for API keys instead of hardcoding them.

### 3. Add Documents

Place your admission documents (PDF or TXT) in the `data/` directory:

```bash
data/
├── 2024_HK1_HN_de_an_tuyen_sinh.pdf
├── 2025_HCM_faq_tuyen_sinh.txt
└── ...
```

**File naming convention** (optional but recommended for metadata auto-extraction):

```
{year}_{semester}_{campus}_{document_type}.pdf
```

| Field | Example Values |
|---|---|
| `year` | `2024`, `2025` |
| `semester` | `HK1`, `HK2` |
| `campus` | `HN` (Hà Nội), `HCM` (TP.HCM), `DN` (Đà Nẵng) |
| `document_type` | `de_an_tuyen_sinh`, `faq`, `thong_bao` |

### 4. Build Index

```bash
# Index all documents (first time)
python ingest.py

# Force full re-index
python ingest.py --force

# Check index status
python ingest.py --status
```

### 5. Run the Application

**Option A — Streamlit UI** (recommended for development):

```bash
streamlit run app.py
```

**Option B — FastAPI backend** (for production / API consumers):

```bash
python api.py
# or
uvicorn api:app --host 0.0.0.0 --port 8000
```

| Interface | URL |
|---|---|
| Streamlit Chat | `http://localhost:8501` |
| Static Frontend | `http://localhost:8000/app` |
| API Docs (Swagger) | `http://localhost:8000/docs` |
| API Docs (ReDoc) | `http://localhost:8000/redoc` |

---

## 🤖 Agent Tools

The chatbot operates as an **AI Agent** with automatic intent detection. When a user's question matches a tool pattern, the agent invokes the appropriate tool and enriches the LLM context with structured data.

| # | Tool | Trigger Example | Description |
|---|---|---|---|
| 1 | 🔍 **Search Admission Info** | _"Điểm chuẩn CNTT năm 2024?"_ | Full-text + semantic search across the knowledge base |
| 2 | 📊 **Compare Programs** | _"So sánh ngành CNTT và KHMT"_ | Side-by-side comparison of multiple programs |
| 3 | 🎯 **Calculate Admission** | _"25.5 điểm có đỗ CNTT không?"_ | Estimate admission probability based on scores |
| 4 | 🎓 **Get Program List** | _"Trường có những ngành nào?"_ | Browse available academic programs |
| 5 | 💰 **Search Scholarship** | _"Chính sách học bổng?"_ | Find scholarship and financial aid info |
| 6 | 📅 **Get Schedule** | _"Lịch tuyển sinh 2025?"_ | Admission timeline and deadlines |
| 7 | 📝 **OCR Document** | _(Upload image)_ | Extract text from transcripts and certificates |

---

## 📡 API Reference

### Chat Endpoints

#### `POST /chat` — Synchronous Chat

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Điểm chuẩn ngành CNTT năm 2024?"}'
```

**Response:**

```json
{
  "answer": "Theo Đề án tuyển sinh 2024, điểm chuẩn ngành CNTT...",
  "citations": [
    {
      "index": 1,
      "source_file": "2024_de_an_tuyen_sinh.pdf",
      "page_number": 12,
      "admission_cycle": "2024-2025",
      "confidence": 0.92
    }
  ],
  "warnings": [],
  "has_low_confidence": false
}
```

#### `POST /chat/stream` — Streaming Chat (SSE)

```bash
curl -N http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Các phương thức xét tuyển?"}'
```

**SSE Events:**

```
data: {"token": "Theo"}
data: {"token": " tài"}
data: {"token": " liệu..."}
data: {"done": true, "full_answer": "...", "citations": [...], "warnings": [...]}
```

### System Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check |
| `GET` | `/status` | System status (engine, index stats) |
| `GET` | `/tools` | List available agent tools |
| `GET` | `/profile` | View auto-detected user profile |
| `DELETE` | `/profile` | Reset user profile |
| `POST` | `/session/clear` | Clear current chat session |
| `GET` | `/ingest/status` | Check document index status |
| `POST` | `/ingest` | Trigger document ingestion (background) |

---

## 🧩 RAG Pipeline Deep Dive

### Document Processing Flow

```
PDF/TXT files → Doc Loader → Doc Parser → Chunker → Indexer → FAISS + BM25
                    │              │           │           │
                    │              │           │           └── Embedding: paraphrase-multilingual-mpnet-base-v2
                    │              │           │
                    │              │           └── Table-aware splitting
                    │              │               • Text segments → child chunks (300 chars)
                    │              │               • Table segments → preserved as single chunks
                    │              │               • Parent chunks (1200 chars) for context
                    │              │
                    │              └── Layout-aware parsing
                    │                  • Primary: pdfplumber (tables + layout)
                    │                  • Fallback: PyMuPDF (fast text extraction)
                    │
                    └── Auto metadata extraction from filename
```

### Retrieval Pipeline

```
User Query
    │
    ├──→ FAISS Dense Search (top-15)  ──┐
    │                                    ├──→ RRF Fusion ──→ Cross-Encoder Rerank ──→ Top-5
    └──→ BM25 Sparse Search (top-15) ──┘         │                    │
              │                                    │                    │
              └── Query expansion                  │                    └── mmarco-mMiniLMv2
                  (Vietnamese synonyms)            │                         (multilingual)
                                                   │
                                              Table Enrichment
                                              (inject table chunks
                                               from same source file)
```

### Key Hyperparameters

| Parameter | Value | Purpose |
|---|---|---|
| `CHILD_CHUNK_SIZE` | 300 chars | Small chunks for precise retrieval |
| `PARENT_CHUNK_SIZE` | 1200 chars | Large chunks for full LLM context |
| `DENSE_TOP_K` | 15 | FAISS candidates before reranking |
| `SPARSE_TOP_K` | 15 | BM25 candidates before reranking |
| `RERANK_TOP_K` | 5 | Final results after cross-encoder |
| `HYBRID_ALPHA` | 0.5 | Dense vs. Sparse balance (0=BM25 only, 1=FAISS only) |
| `CONFIDENCE_THRESHOLD` | 0.35 | Below this → warn user to verify |

---

## 💾 Memory System

The chatbot maintains **three layers of memory**, all persisted in a SQLite database:

```
┌─────────────────────────────────────────────────────────┐
│                    MemoryManager                         │
│                                                          │
│  ┌────────────────┐  ┌──────────────┐  ┌─────────────┐ │
│  │  Short-Term    │  │   Profile    │  │  Episodic   │ │
│  │  Memory        │  │   Memory     │  │  Memory     │ │
│  │                │  │              │  │             │ │
│  │ • Chat history │  │ • Interests  │  │ • Past Q&A  │ │
│  │ • 50 turns max │  │ • Score est. │  │ • Uploads   │ │
│  │ • Per session  │  │ • Region     │  │ • 100 max   │ │
│  │                │  │ • Certs      │  │ • Summaries │ │
│  └────────────────┘  └──────────────┘  └─────────────┘ │
│           │                  │                 │         │
│           └──────────────────┼─────────────────┘         │
│                              ▼                           │
│                    SQLite (memory.db)                     │
└─────────────────────────────────────────────────────────┘
```

| Layer | Scope | Auto-populated | Purpose |
|---|---|---|---|
| **Short-Term** | Current session | ✅ | Conversation context for multi-turn chat |
| **Profile** | Cross-session | ✅ | Auto-detects interests, scores, region, certificates |
| **Episodic** | Cross-session | ✅ | Remembers past questions for better context |

---

## 📸 OCR Pipeline

Upload images of academic transcripts (học bạ) or certificates and the system will:

1. **Preprocess** — deskew, denoise, binarize the image
2. **Detect tables** — PPStructure for table region detection
3. **OCR** — PaddleOCR text extraction with confidence scores
4. **Post-process** — Parse subject names, scores (HK1, HK2, cả năm) into structured data
5. **LLM Analysis** — Present results in a clean Markdown table with insights

```bash
# Install OCR dependencies (GPU)
pip install paddlepaddle-gpu==2.6.1.post120 -f https://www.paddlepaddle.org.cn/whl/windows/mkl/avx/stable.html
pip install "paddleocr>=2.7.0,<3.0.0" opencv-python

# Install OCR dependencies (CPU only)
pip install paddlepaddle "paddleocr>=2.7.0,<3.0.0" opencv-python
```

---

## 🔌 MCP Server

The project includes a [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server, allowing external AI agents (e.g., Claude Desktop, Cursor) to use the admission tools directly.

```bash
# Start the MCP server (STDIO transport)
python -m src.mcp.server

# With debug logging
DEBUG=1 python -m src.mcp.server
```

**Available MCP Tools:**

- `ocr_document` — Extract text from document images
- `search_admission_info` — Search the knowledge base
- `compare_programs` — Compare academic programs
- `calculate_admission_chance` — Estimate admission probability
- `get_program_list` — List available programs
- `search_scholarship` — Find scholarship information
- `get_admission_schedule` — Get admission timeline

---

## ⚙️ Tech Stack

| Component | Technology |
|---|---|
| **LLM** | NVIDIA Llama-3.1 Nemotron 70B via [OpenRouter](https://openrouter.ai/) |
| **Embedding** | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768-dim, local) |
| **Reranker** | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (multilingual, local) |
| **Vector DB** | FAISS (CPU) |
| **Sparse Search** | BM25 (rank-bm25) |
| **PDF Parsing** | pdfplumber (primary) + PyMuPDF (fallback) |
| **OCR** | PaddleOCR + PPStructure |
| **Memory** | SQLite (WAL mode) |
| **Backend** | FastAPI + Uvicorn |
| **Frontend** | Streamlit / Vanilla HTML+CSS+JS |
| **Framework** | LangChain |
| **Protocol** | MCP (Model Context Protocol) |

---

## 🛠️ Development

### Debug Individual Modules

Each module can be tested independently:

```bash
python -m src.rag.doc_loader       # Test document loading
python -m src.rag.doc_parser       # Test PDF/TXT parsing
python -m src.rag.chunker          # Test chunking pipeline
python -m src.rag.indexer          # Build and inspect index
python -m src.rag.retriever        # Test retrieval quality
python -m src.memory.memory        # Test memory operations
python -m src.llm.llm_chain        # Test LLM connectivity
python -m src.llm.prompt_templates # Inspect prompt construction
python -m src.llm.response_builder # Test response formatting
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | _(set in config.py)_ | API key for LLM provider |
| `DEBUG` | `0` | Enable debug logging for MCP server |

### Configuration Tuning

All hyperparameters are centralized in [`config.py`](config.py). Key tuning knobs:

- **Retrieval quality**: Adjust `DENSE_TOP_K`, `SPARSE_TOP_K`, `RERANK_TOP_K`, `HYBRID_ALPHA`
- **Chunk granularity**: Adjust `CHILD_CHUNK_SIZE`, `PARENT_CHUNK_SIZE` and overlaps
- **LLM behavior**: Adjust `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`
- **Memory capacity**: Adjust `SHORT_TERM_MAX_TURNS`, `EPISODIC_MAX_ENTRIES`

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">
  Built with ❤️ for CMC University Admission Counseling
</p>
