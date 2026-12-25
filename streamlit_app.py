"""Streamlit Community Cloud entrypoint for legal-doc-analyzer."""

import os
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st  # noqa: E402

from legal_doc_analyzer.ui import main  # noqa: E402

SECRET_KEYS = (
    "NEURAL_DEEP_API_KEY",
    "NEURALDEEP_API_KEY",
    "LLM_API_KEY",
    "LLM_MODEL",
    "LLM_BASE_URL",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_TOKENS",
    "LLM_MAX_INPUT_CHARS",
    "EMBEDDING_BACKEND",
    "EMBEDDING_MODEL",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_API_KEY",
    "ENABLE_OCR",
)


def _bridge_streamlit_secrets() -> None:
    """Expose top-level Streamlit Cloud secrets as environment variables."""
    try:
        for key in SECRET_KEYS:
            value = st.secrets.get(key)
            if isinstance(value, str | int | float) and str(value).strip():
                os.environ.setdefault(key, str(value))
    except Exception:
        # Local runs without .streamlit/secrets.toml rely on .env / OS env.
        return


_bridge_streamlit_secrets()
main()
