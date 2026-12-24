from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class TracingConfig(BaseModel):
    enabled: bool = False
    app: str | None = None
    site: str | None = None
    api_key: str | None = None
    app_key: str | None = None

class LLMConfig(BaseModel):
    base_url: str
    api_key: str

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )
    
    llm: LLMConfig
    tracing: TracingConfig = Field(default_factory=TracingConfig)
    
@lru_cache
def get_settings() -> Settings:
    return Settings()