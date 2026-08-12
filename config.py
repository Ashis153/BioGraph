import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    GROQ_API_KEY: str = "your-groq-api-key"

    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "password"

    VECTOR_COLLECTION_NAME: str = "clinical_scientific_docs"
    EMBEDDING_MODEL: str = "text-embedding-3-large"
    GROQ_MODEL: str = "llama-3.3-70b-versatile"


settings = Settings()