import os
from pathlib import Path
from typing import Literal, List, Dict, Union, Annotated
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import (
    BaseModel, 
    EmailStr, 
    SecretStr, 
    HttpUrl, 
    DirectoryPath, 
    Field, 
    model_serializer,
    model_validator,
    AfterValidator
)

def validate_is_new_file(path: Path) -> Path:
    """Ensure the file doesn't exist but its parent directory does."""
    if path.exists():
        raise ValueError(f"File already exists at: {path}")
    if not path.parent.exists():
        raise ValueError(f"Parent directory does not exist: {path.parent}")
    return path

NewPath = Annotated[Path, AfterValidator(validate_is_new_file)]

FDA_BASE_URL: HttpUrl = "https://api-datadashboard.fda.gov/v1/"

FILTERS = Annotated[
    Dict[str, List[Union[str, int, float]]], 
    Field(
        description = "Defines fieldnames and values to narrow result set returned."
    )
]

ENDPOINT = Annotated[
    Literal[
            "inspections_classifications", 
            "inspections_citations",
            "compliance_actions",
            "import_refusals"
    ],
    Field(
        description = "Endpoint of the FDA Data Dashboard API"
    )
]

class FDAHeader(BaseSettings):
    """
    header for FDA API access
    """
    content_type: str = Field(
        default = "application/json",
        serialization_alias = "Content-Type"
    )
    fda_email: EmailStr = Field(
        description = "Your email used to register with FDA Data Dashboard API",
        serialization_alias = "Authorization-User"
    )
    fda_api_key: SecretStr = Field(
        description = "API key for accessing the FDA Data Dashboard API",
        serialization_alias = "Authorization-Key"
    )
    model_config = SettingsConfigDict(
        env_file = Path(__file__).resolve().parent.parent.parent / ".env", 
        extra = "ignore"
    )

class FDARequestBody(BaseModel):
    """
    content of the body structure/parameters for POST requests to FDA API
    """
    columns: List[str] = Field(
        default = [],
        description = "Indicates which fieldnames (columns) to return in the result set."
    )
    filters: FILTERS
    returntotalcount: bool = Field(
        default = False,
        description = "Determines whether the total count of records matching the request is returned in the response key totalrecordcount."
    )
    rows: int = Field(
        default = 5000,
        description = "The maximum number of rows to return in the result set."
    )
    sort: str = Field(
        default = "",
        description = "The fieldname (column) to use for sorting the result set."
    )
    sortorder: Literal["asc", "desc"] = Field(
        default = "asc",
        description = "The order of sorting applied (asc or desc)."
    )
    start: int = Field(
        default = 1,
        description = "The first row to be returned within the matching result set."
    )

class FDAUrl(BaseModel):
    """
    Endpoint and content of POST body structure for FDA API requests  
    """
    base_url: HttpUrl = Field(
        default = FDA_BASE_URL, 
        description = "base url of the FDA Data Dashboard API"
    )
    endpoint: ENDPOINT

    @model_serializer
    def ser(self) -> str:
        return f"{self.base_url}{self.endpoint}"
    

class FDARecord(BaseModel):
    InspectionID: str | None
    FEINumber: str | None
    LegalName: str | None
    AddressLine1: str | None
    AddressLine2: str | None
    City: str | None
    StateCode: str | None
    State: str | None
    ZipCode: str | None
    CountryCode: str | None
    CountryName: str | None
    InspectionEndDate: str | None
    FiscalYear: str | None
    ProgramArea: str | None
    CitationID: str | None
    ActCFRNumber: str
    ShortDescription: str
    LongDescription: str
    FirmProfile: HttpUrl

class FDARecordProcessed(BaseModel):
    id: str
    record: FDARecord
    vector_text: str


class QdrantSettings(BaseSettings):
    mode: Literal["local", "remote"] = Field(default = "remote")
    host: str | None = Field(default = "qdrant")
    port: int | None = Field(default = 6333)
    path: DirectoryPath | None = Field(default = None)
    model_config = SettingsConfigDict(env_prefix = "qdrant_")

    @model_validator(mode="after")
    def validate_connection_params(self):
        if self.mode == "local":
            if not self.path:
                raise ValueError("In 'local' mode, 'path' must be provided and must be a valid DirectoryPath.")
        elif self.mode == "remote":
            if not self.host or not self.port:
                raise ValueError("In 'remote' mode, both 'host' and 'port' must be provided.")       
        return self
    
class Query(BaseModel):
    query: str

class Response(BaseModel):
    response: str
    references: List[Dict]

class AppSettings(BaseSettings):
    
    # data/store stuff
    data_path: DirectoryPath | NewPath = Field(default = "/data/dataset")
    cache_path: DirectoryPath | NewPath = Field(default = "/data/cache")
    collection_name: str = Field(default = "inspections_citations")
    
    # models
    llm_url: HttpUrl = Field(default = "http://llama:8080/v1")
    llm_download_link: HttpUrl = Field(default = "https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-UD-Q4_K_XL.gguf")
    dense_embedding_model: str = Field(default = "BAAI/bge-small-en-v1.5")
    sparse_embedding_model: str = Field(default ="prithivida/Splade_PP_en_v1")
    reranker_model: str = Field(default = "BAAI/bge-reranker-base")
    top_k_dense: int = Field(default = 20)
    top_k_sparse: int = Field(default = 20)
    top_k_fusion: int = Field(default = 10)
    top_k_final: int = Field(default = 6)

    model_config = SettingsConfigDict(extra="ignore")