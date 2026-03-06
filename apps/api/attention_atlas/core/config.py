from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "AttentionAtlas API"
    api_prefix: str = "/v1"
    database_url: str = "postgresql+asyncpg://attention_atlas:attention_atlas@postgres:5432/attention_atlas"
    trace_dir: Path = Path("/app/data/traces")
    local_trace_dir: Path = Path("data/traces")
    metrics_enabled: bool = True
    max_stream_batch: int = 250
    max_attention_frames_per_batch: int = 80
    default_adapter: str = "mock"
    retention_enabled: bool = True
    retention_days: int = 14

    model_config = SettingsConfigDict(env_file=".env", env_prefix="ATTN_", extra="ignore")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
