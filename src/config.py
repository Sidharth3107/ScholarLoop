from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _detect_api_key() -> str:
    try:
        import streamlit as st
        if hasattr(st, "secrets"):
            try:
                key = st.secrets.get("GOOGLE_API_KEY")
                if key:
                    return key
            except Exception:
                pass
    except Exception:
        pass

    env_key = os.getenv("GOOGLE_API_KEY")
    if env_key:
        return env_key

    try:
        from dotenv import load_dotenv
        load_dotenv()
        return os.getenv("GOOGLE_API_KEY", "")
    except Exception:
        return ""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: str = Field(default_factory=_detect_api_key)

    fast_model: str = "gemini-2.5-flash"
    writing_model: str = "gemini-2.5-flash"

    max_iterations: int = 3
    max_papers_per_iteration: int = 5

    requests_per_minute: int = 5

    extraction_max_tokens: int = 2048
    evaluation_max_tokens: int = 2048
    writing_max_tokens: int = 8192

    arxiv_delay_seconds: float = 3.0
    arxiv_num_retries: int = 3

    output_dir: Path = Field(default_factory=lambda: Path.cwd())


def get_settings(api_key_override: str | None = None) -> Settings:
    settings = Settings()
    if api_key_override:
        settings.google_api_key = api_key_override
    return settings
