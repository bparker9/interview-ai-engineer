import os
import logging
from fastapi import FastAPI, Request, HTTPException
from contextlib import asynccontextmanager
from qdrant_client import AsyncQdrantClient
from fastembed import TextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from fda_regulations.app.graph import ComplianceContext, ComplianceGraph
from fda_regulations.core import run_ingestion
from fda_regulations.schemas import AppSettings, Query, Response


logging_cfg = {
    "level": logging.INFO,
    "format": "%(asctime)s [%(levelname)s] %(name)s (line %(lineno)d): %(message)s",
    "handlers": [logging.StreamHandler()]
}
logging.basicConfig(**logging_cfg)

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan manager using the default ThreadPoolExecutor to offload 
    the blocking ingestion process.

    - adds relevant objects to the app state (langgraph engine, store client, etc.)
    - Pre-existing collection with name "inspections_citations" is deleted and 
    new collection with same name is created.
    """
    # add persistent objects to the app state
    settings = AppSettings()

    # upload jsonl data to qdrant

    dense_encoder = TextEmbedding(model_name=settings.dense_embedding_model)
    app.state.dense_encoder = dense_encoder

    sparse_encoder = SparseTextEmbedding(model_name = settings.sparse_embedding_model)
    app.state.sparse_encoder = sparse_encoder

    reranker = TextCrossEncoder(model_name=settings.reranker_model)
    app.state.reranker = reranker

    client = AsyncQdrantClient(
        host = settings.qdrant_settings.host,
        port = settings.qdrant_settings.port
    )
    app.state.client = client

    context = ComplianceContext(
        client = client,
        dense_encoder = dense_encoder,
        sparse_encoder = sparse_encoder,
        reranker = reranker,
        collection_name = settings.collection_name
        
    )
    app.state.context = context
    graph = ComplianceGraph(url = str(settings.llm_url))
    app.state.engine = graph.compliance_graph

    col_name = settings.collection_name
    
    # Check if we actually need to trigger the ingestion logic
    exists = await client.collection_exists(collection_name=col_name)
    is_empty = True
    
    if exists:
        info = await client.get_collection(collection_name=col_name)
        is_empty = (info.points_count == 0)

    # Only call run_ingestion if the collection is gone or has no data
    if not exists or is_empty:
        logger.info(f"Collection {col_name} needs data. Running ingestion...")
        await run_ingestion(
            dense_encoder,
            sparse_encoder,
            settings.qdrant_settings,
            settings.data_path,
            settings.collection_name
        )
    else:
        logger.info(f"Collection {col_name} already populated. Skipping ingestion.")
    yield
    await client.close()
    logger.info("Shutting down")

app = FastAPI(title="FDA Regulations", lifespan = lifespan)

@app.get("/")
async def root():
    """Verify environment variables are correctly injected."""
    return {
        "service": "FDA-Regulations-API",
        "llm_url": os.getenv("LLM_URL"),
        "status": "ready"
    }

# @app.get("/test-llm")
# async def test_llm():
#     """Check connectivity to the llama.cpp server."""
#     llm_url = os.getenv("LLM_URL", "http://llama:8080")
#     try:
#         async with httpx.AsyncClient() as client:
#             # llama.cpp server health endpoint
#             response = await client.get(f"{llm_url}/health", timeout=5.0)
#             return {
#                 "connectivity": "success",
#                 "llm_response": response.json()
#             }
#     except Exception as e:
#         return {
#             "connectivity": "failed",
#             "error": str(e),
#             "target_url": llm_url
#         }

@app.post("/query")
async def query_engine(request: Request, body: Query):
    """
    Invokes the LangGraph workflow to retrieve, rerank, and analyze FDA citations.
    """
    engine = request.app.state.engine    
    try:
        result = await engine.ainvoke(
            {"query": body.query},
            context = app.state.context,
            config = {"recursion_limit": 2000}
        )
        
        return Response(
            response  = result["response"],
            references = result["final"]
        )
        
    except Exception as e:
        logger.error(f"Workflow execution failed: {e}")
        raise HTTPException(
            status_code=500, 
            detail="An error occurred during analysis."
        )