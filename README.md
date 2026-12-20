# Invest Telangana 2026 — RAG Copilot

A lightweight, sidebar-driven **Hybrid RAG Copilot** for querying the _Invest Telangana Global Summit 2026 Report_. Built with a semantic-weighted retrieval pipeline (**60% FAISS / 40% BM25**), HuggingFace embeddings, Groq inference, and a slate-blue Streamlit dashboard.

---

## Quick Overview

| Component              | Implementation                                                         |
| :--------------------- | :--------------------------------------------------------------------- |
| **Interface**          | Streamlit (`app.py`) with slate-blue theme & one-click sidebar prompts |
| **Retrieval Strategy** | `EnsembleRetriever` — FAISS dense (`60%`) + BM25 sparse (`40%`)        |
| **Chunking**           | `RecursiveCharacterTextSplitter` (`size=800`, `overlap=120`)           |
| **Embeddings**         | `sentence-transformers/all-MiniLM-L6-v2`                               |
| **LLM**                | Groq (`openai/gpt-oss-20b`, `temperature=0.0`)                         |
| **Grounding**          | Strict context-only prompt with page number & `chunk_id` citations     |

---

## How It Works

```text
PDF Report (data/)
      │
      ▼
PyPDFLoader + RecursiveCharacterTextSplitter (800 / 120)
      │
      ├──► FAISS Vector Index (semantic search, k=4, weight=0.6)
      └──► BM25 Keyword Index (exact match, k=4, weight=0.4)
                  │
                  ▼
      EnsembleRetriever (Hybrid Context)
                  │
                  ▼
      ChatGroq (openai/gpt-oss-20b) ──► Grounded Answer + Source Expander
```
