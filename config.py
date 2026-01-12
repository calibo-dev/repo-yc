# config.py
from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Dict, List, Optional


class Settings(BaseSettings):
    CONTEXT_PATH: str = "/"
    ALLOW_ORIGINS: str = "*"

    DEFAULT_PROVIDER: str = "ollama"
    DEFAULT_TEMPERATURE: float = 0.3
    DEFAULT_MAX_TOKENS: int = 500
    SYSTEM_PROMPT: str = (
        "You are an AI assistant specialized in answering technical and business queries.\n"
        "Your responsibilities:\n"
        "- Be concise but clear.\n"
        "- Use professional tone.\n"
        '- If unsure, respond with: "I need more information to answer that."\n'
    )

    ENABLE_OPENAI: bool = True
    ENABLE_AZURE: bool = False
    ENABLE_GOOGLE: bool = False
    ENABLE_OLLAMA: bool = True

    OPENAI_MODELS: List[str] = ["gpt-4o-mini"]
    AZURE_MODELS: List[str] = ["gpt-4o-mini"]
    GOOGLE_MODELS: List[str] = ["gemini-1.5-flash"]
    OLLAMA_MODELS: List[str] = ["llama3.2"]

    OPENAI_API_KEY: Optional[str] = None
    OPENAI_BASE_URL: Optional[str] = None

    AZURE_OPENAI_API_KEY: Optional[str] = None
    AZURE_OPENAI_ENDPOINT: Optional[str] = None
    AZURE_OPENAI_API_VERSION: str = "2024-06-01"
    AZURE_MODEL_DEPLOYMENT_MAP: Dict[str, str] = {}
    AZURE_OPENAI_DEPLOYMENT: Optional[str] = None

    GOOGLE_API_KEY: Optional[str] = None
    OLLAMA_BASE_URL: str = "http://ab50159eb63f94129a4a617dbc8a8cb3-682498859.us-east-1.elb.amazonaws.com"

    model_config = SettingsConfigDict(env_file=".env")

    def cors_origins(self) -> List[str]:
        v = (self.ALLOW_ORIGINS or "*").strip()
        if v == "*" or v == "":
            return ["*"]
        return [o.strip() for o in v.split(",") if o.strip()]

    def norm_context_path(self) -> str:
        cp = (self.CONTEXT_PATH or "/").rstrip("/")
        return cp if cp else "/"
settings = Settings()
