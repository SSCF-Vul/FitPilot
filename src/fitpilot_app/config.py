from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class FitPilotSettings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
    rrf_k: int = int(os.getenv("RAG_RRF_K", "20"))
    rrf_bm25_weight: float = float(os.getenv("RAG_RRF_BM25_WEIGHT", "1.2"))
    rrf_dense_weight: float = float(os.getenv("RAG_RRF_DENSE_WEIGHT", "0.8"))
    workout_db_path: Path = Path(
        os.getenv("FITPILOT_DB_PATH", str(PROJECT_ROOT / "data" / "fitpilot_workouts.db"))
    )
    checkpoint_db_path: Path = Path(
        os.getenv("CHECKPOINT_DB_PATH", str(PROJECT_ROOT / "data" / "fitpilot_checkpoints.db"))
    )
    kb_path: Path = PROJECT_ROOT / "data" / "fitness_kb.md"
    kb_embeddings_cache_path: Path = PROJECT_ROOT / "data" / "kb_embeddings.json"
    session_secret_path: Path = PROJECT_ROOT / "data" / ".session_secret"
    session_secret: str = os.getenv("FITPILOT_SESSION_SECRET", "")
    llm_timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
    max_history_messages: int = int(os.getenv("MAX_HISTORY_MESSAGES", "8"))
    max_react_rounds: int = int(os.getenv("MAX_REACT_ROUNDS", "2"))
    max_tool_calls: int = int(os.getenv("MAX_TOOL_CALLS", "4"))
    task_ttl_minutes: int = int(os.getenv("TASK_TTL_MINUTES", "30"))
    host: str = os.getenv("HOST", "127.0.0.1")
    port: int = int(os.getenv("PORT", "8080"))


settings = FitPilotSettings()
