from pydantic import Field, FilePath, HttpUrl, BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

class Query(BaseModel):
    query: str

class AppSettings(BaseSettings):
    # other services
    qdrant_host: str = Field(default="qdrant")
    qdrant_port: int = Field(default=6333)
    llm_url: HttpUrl = Field(default="http://llama:8080/v1")
    
    # data/store stuff
    data_path: FilePath = Field(default="/data/processed/inspections_citations.jsonl")
    collection_name: str = Field(default="inspections_citations")
    
    # other models
    dense_embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    sparse_embedding_model: str = Field(default='prithivida/Splade_PP_en_v1')
    reranker_model: str = Field(default="BAAI/bge-reranker-base")

    model_config = SettingsConfigDict(
        env_file=".env", 
        extra="ignore"
    )