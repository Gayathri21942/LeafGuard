"""Hugging Face Spaces entrypoint (Gradio/Streamlit SDK slots are free on CPU).

HF Spaces proxies traffic to whatever listens on port 7860, so we run the
FastAPI app directly — no Gradio dependency required.
"""

import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "7860")),
        workers=1,
    )
