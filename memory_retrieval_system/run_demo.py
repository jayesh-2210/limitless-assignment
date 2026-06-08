#!/usr/bin/env python3
"""
Run the Memory & Retrieval System demo.

    python3 run_demo.py

Then open http://127.0.0.1:8000 in your browser. No Postgres, Redis, or API
keys required -- it seeds two fictional companies (a manufacturer and a
trading firm) on first run and serves a small chat UI for sending messages
and asking questions.

Set OPENAI_API_KEY (or wire in your preferred provider in app/embeddings.py
and demo/server.py's composer) to see the "smarter, costlier" side of the
graceful-degradation design instead of the offline path.
"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("demo.server:app", host="127.0.0.1", port=8000, reload=False)
