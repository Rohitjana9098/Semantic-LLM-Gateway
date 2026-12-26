# Semantic LLM Gateway & Cost-Routing Proxy

A lightweight, systems-level GenAI proxy that sits in front of upstream LLM providers to **eliminate redundant API calls via semantic caching**, **route prompts by complexity**, and **track real-time cost savings in USD and INR (₹)**.

Built with **FastAPI**, **ChromaDB**, **SQLite**, **Streamlit**, and **Plotly** — featuring a clean **Cloud Paper** observability dashboard.

---

## Dashboard Preview

> *Add your screenshot to `docs/dashboard.png` after taking a capture of `http://localhost:8501`.*

![Cloud Paper Streamlit Dashboard](docs/dashboard.png)

---

## Architecture & Request Flow

```text
Client / Streamlit Dashboard
            │
            ▼
   ┌──────────────────┐
   │  FastAPI Proxy   │  (POST /ask)
   └────────┬─────────┘
            │
            ▼
   ┌──────────────────┐     HIT (Similarity ≥ 0.92)
   │  ChromaDB Cache  ├────────────────────────────► Return cached reply
   │  (4-hr TTL)      │                              (0 tokens, ~18 ms)
   └────────┬─────────┘
            │ MISS (or Bypass Keyword)
            ▼
   ┌──────────────────┐
   │   Complexity     │  Zero-latency regex/rule scorer (0–100)
   │    Inspector     │
   └────────┬─────────┘
            │
     ┌──────┴──────┐
     │             │
Score < 40    Score ≥ 40
     ▼             ▼
┌─────────┐   ┌────────────┐
│  FAST   │   │   HEAVY    │
│  Groq   │   │ OpenRouter │
└────┬────┘   └──────┬─────┘
     └───────┬───────┘
             ▼
   ┌──────────────────┐
   │  SQLite Tracker  │  Logs latency, tokens, USD/INR savings
   └──────────────────┘
