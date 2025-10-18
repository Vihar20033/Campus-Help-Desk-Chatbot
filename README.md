# Campus Helpdesk — Streamlit (Medium-scale scaffold) [Groq-only optional]

This is a runnable medium-scale **Campus Helpdesk** Streamlit app (local-only retrieval).
It uses sentence-transformers embeddings + FAISS if available (falls back to scikit-learn cosine search).
Includes an Admin page to edit the KB and rebuild the index.

## What's included
- `app_streamlit.py` — main Streamlit app (User + Admin pages).
- `build_index.py` — builds embeddings and saves index (FAISS if available).
- `data/kb.csv` — sample knowledge base (30 Q/A entries).
- `utils/embeddings.py` — embedding helpers.
- `utils/search.py` — search helpers (FAISS / sklearn fallback).
- `requirements.txt` — Python packages.
- `.env.example` — environment variables example.

## Optional LLM (Groq)
This project **does not require** any cloud LLM to run. If you want to enable RAG generation using Groq, set `GROQ_API_KEY` in `.env` and add a small provider wrapper to call Groq API. The local demo will run fine without any cloud API keys.

## Quick setup (Linux / macOS / WSL)
1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate
```
(Windows PowerShell: `python -m venv venv; .\venv\Scripts\Activate`)

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Build the index (creates `index/` with metadata and optional faiss index):
```bash
python build_index.py
```

4. Run the Streamlit app:
```bash
streamlit run app_streamlit.py
```

Open `http://localhost:8501` in your browser.

