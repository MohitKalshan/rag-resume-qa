from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All config comes from env vars / .env — no getpass, no hardcoded keys."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    cohere_api_key: SecretStr
    cohere_model: str = "command-a-03-2025"
    temperature: float = 0.3

    embedding_model: str = "all-MiniLM-L6-v2"
    vector_store_dir: Path = Path("vector_store")

    chunk_size: int = 500
    chunk_overlap: int = 100

    top_k: int = 5
    # Cosine similarity cutoff. Equivalent to the notebook's L2 threshold of 1.7
    # (for unit vectors: L2^2 = 2 - 2*cos  ->  cos = 1 - 1.7/2 = 0.15).
    min_similarity: float = 0.15


# Display name -> Cohere model id. Live chat models as of Nov 2026
# (command-r / command-r-plus were removed on 2025-09-15).
CHAT_MODELS: dict[str, str] = {
    "Command A": "command-a-03-2025",
    "Command A+": "command-a-plus-05-2026",
    "Command A Reasoning": "command-a-reasoning-08-2025",
    "Command R7B (fast)": "command-r7b-12-2024",
}


@lru_cache
def get_settings() -> Settings:
    return Settings()
