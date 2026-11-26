import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
EMBEDDING_DIM = 384
DEFAULT_QDRANT_COLLECTION = "entertainment_titles"


class ConfigError(RuntimeError):
    pass

def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ConfigError(
            f"Missing required environment variable '{name}'. "
            "Copy .env.example to .env and set it."
        )
    return value

@dataclass(frozen=True)
class Settings:
    tmdb_api_key: str
    tmdb_read_api_key: str
    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection: str = DEFAULT_QDRANT_COLLECTION
    embedding_model: str = EMBEDDING_MODEL_NAME
    embedding_dim: int = EMBEDDING_DIM

def load_settings() -> Settings:
    return Settings(
        tmdb_api_key=_require("TMDB_API_KEY"),
        tmdb_read_api_key=_require("TMDB_READ_API_KEY"),
        qdrant_url=_require("QDRANT_URL"),
        qdrant_api_key=_require("QDRANT_API_KEY"),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", DEFAULT_QDRANT_COLLECTION),
    )