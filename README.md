#Agentic RAG Pipeline

> An advanced AI pipeline demonstrating agentic behavior with self-correction, featuring LangGraph, LangChain, and LangSmith integration.



## 🎯 Overview

This is an intelligent AI pipeline that combines:
- **Real-time Weather Data** via OpenWeatherMap API
- **PDF-based RAG** (Retrieval-Augmented Generation) with Qdrant vector database
- **Agentic Self-Correction** with query rewriting and relevance grading
- **LangSmith Tracing** for full observability

## ✨ Key Features

### 🤖 Agentic Self-Correction Loop
Unlike traditional RAG pipelines, this implements a **feedback loop**:
1. Retrieve documents from vector store
2. **Grade** relevance using LLM
3. If irrelevant → **Rewrite** query → **Retry** (up to 3 attempts)
4. If relevant → Generate answer

This prevents hallucinations and improves answer quality.

### 🧩 Advanced Chunking
- **Recursive Character Splitting** with separator hierarchy: `["\n\n", "\n", " ", ""]`
- **15-20% overlap** (150-200 chars) for context preservation
- Semantic boundary awareness

### 📊 Collection Management
- List all ingested PDFs
- Delete specific files
- Clear entire collection
- Duplicate detection

### 🔍 LangSmith Integration
Full tracing of:
- LLM calls
- Retrieval steps
- Grading decisions
- Query rewrites

## 🏗️ Architecture

```
neuradynamics/
├── core/         # LLM client with LangSmith wrapper
├── agents/       # LangGraph pipeline with decision routing
├── rag/          # Retriever with grading + recursive chunking
├── storage/      # Qdrant vector database client
└── ui/           # Streamlit interface
```

## 🚀 Quick Start

### Prerequisites
- Python 3.13+
- OpenAI API key
- LangSmith API key
- OpenWeatherMap API key
- Qdrant Cloud instance

### Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd Neuradynamics
```

2. **Create virtual environment**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment**
```bash
cp .env.example .env
# Edit .env with your API keys
```

### Running the Application

**Streamlit UI:**
```bash
streamlit run app.py
```

**Run Tests:**
```bash
python -m pytest tests/ -v
```

## 📖 Usage

### 1. Weather Queries
```
User: weather in London
→ Fetches real-time weather data
```

### 2. PDF Q&A
```
1. Upload PDF via UI
2. Click "Ingest PDF"
3. Ask questions about the content
→ Uses RAG with self-correction
```

### 3. View LangSmith Traces
1. Go to [smith.langchain.com](https://smith.langchain.com)
2. Select project: **NeuraDynamics**
3. View traces showing:
   - Retrieval
   - Grading (Yes/No for each doc)
   - Query rewriting
   - Final answer generation

## 🧪 Testing

### Test Coverage
- ✅ Weather API integration
- ✅ PDF processing and chunking
- ✅ RAG retrieval logic
- ✅ **Agentic loop with retry** (3 test cases)

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test
python -m pytest tests/test_agentic_loop.py -v
```



## 🎓 Advanced Features 

| Feature | Description | Impact |
|---------|-------------|--------|
| **Agentic Self-Correction** | LLM grades docs, rewrites queries, retries | Reduces hallucinations |
| **Recursive Chunking** | Smart text splitting with overlap | Better context preservation |
| **Collection Management** | Full CRUD for vector store | Production-ready UX |
| **Payload Indexing** | Qdrant index on `metadata.filename` | Fast filtering |
| **Duplicate Detection** | Prevents re-ingesting same file | Efficiency |

## 📁 Project Structure

```
Neuradynamics/
├── src/neuradynamics/       # Main package
│   ├── core/                # LLM client
│   ├── agents/              # LangGraph pipeline
│   ├── rag/                 # Retriever + chunking
│   ├── storage/             # Qdrant client
│   └── ui/                  # Streamlit app
├── tests/                   # Pytest test suite
├── app.py                   # Entry point
└── README.md
```

## 🔧 Configuration

### Environment Variables
```bash
# OpenAI
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small

# LangSmith
LANGSMITH_API_KEY=lsv2_pt_...
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=NeuraDynamics

# Weather
OPENWEATHER_API_KEY=...

# Qdrant
QDRANT_API_URL=https://...
QDRANT_API_KEY=...
QDRANT_COLLECTION=langgraph_docs
```

## 🎯  Compliance

| Requirement | Status | Implementation |
|-------------|--------|----------------|
| LangGraph agentic pipeline | ✅ | `agents/graph.py` |
| Weather API integration | ✅ | `weather_node()` |
| PDF RAG | ✅ | `rag/retriever.py` |
| Decision routing | ✅ | `handle_input()` |
| Embeddings + Vector DB | ✅ | Qdrant Cloud |
| LangSmith evaluation | ✅ | Wrapped OpenAI client |
| Test cases | ✅ | 7 tests in `tests/` |
| Streamlit UI | ✅ | `ui/streamlit_app.py` |
| Clean code | ✅ | Modular package structure |

## 🏆 Highlights 

1. **True Agentic Behavior**: Not just a linear chain—implements cycles with feedback
2. **Production-Ready**: Collection management, error handling, duplicate detection
3. **Best Practices**: Industry-standard structure, comprehensive tests, full observability
4. **Advanced RAG**: Recursive chunking, relevance grading, query rewriting

## 📝 License

MIT

## 👤 Author

Kushal K P 

---

**Built with**: LangChain • LangGraph • LangSmith • OpenAI • Qdrant • Streamlit
