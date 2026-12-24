"""Configuration loaded from environment variables."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for LocalPTC."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Upstream OpenAI-compatible LLM server (Ollama by default)
    UPSTREAM_BASE_URL: str = "http://localhost:11434/v1"
    UPSTREAM_API_KEY: str = "ollama"
    DEFAULT_MODEL: str = "qwen2.5-coder:7b"
    UPSTREAM_TIMEOUT_SEC: float = 120.0

    # State & caching backends
    REDIS_URL: str = "redis://localhost:6379/0"
    DATABASE_URL: str = "sqlite:///./localptc.db"
    TOOL_CACHE_TTL_SEC: int = 300

    # Docker sandbox settings (strictly isolated; never executes raw exec() on host)
    SANDBOX_IMAGE: str = "localptc-sandbox:latest"
    SANDBOX_TIMEOUT_SEC: float = 5.0
    SANDBOX_MEMORY: str = "128m"
    SANDBOX_CPUS: str = "0.5"
    SANDBOX_PIDS_LIMIT: int = 64
    SANDBOX_MAX_STDOUT_BYTES: int = 16384
    SANDBOX_MAX_TOOL_CALLS: int = 50
    SANDBOX_DOCKER_BIN: str = "docker"

    # PTC orchestration
    PTC_MIN_TOOLS: int = 2
    PTC_MAX_RETRIES: int = 1
    PTC_DEFAULT_MODE: str = "auto"  # "auto" | "ptc" | "standard"

    # Demo mock-tools server
    MOCK_TOOLS_URL: str = "http://localhost:8001"
    MOCK_TOOLS_IN_PROCESS: bool = True

    # Compaction defaults
    DEFAULT_COMPACT_THRESHOLD: int = 4096
    ENABLE_LLM_COMPACTION: bool = True

    # API server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    CORS_ORIGINS: str = "*"


settings = Settings()
