import logging
from fastapi import FastAPI, Request, HTTPException
from contextlib import asynccontextmanager
from qdrant_client import AsyncQdrantClient
from fastembed import TextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from fda_regulations.app.graph import ComplianceContext, ComplianceGraph
from fda_regulations.common.core import run_ingestion, collection_exists
from fda_regulations.common.schemas import AppSettings, QdrantSettings, Query, Response
from fda_regulations.pipeline.pipeline import setup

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
    settings = AppSettings()
    qdrant_settings = QdrantSettings()
    
    # NOTE: moved to "fda_pipeline" container
    # try:
    #     await setup(settings, qdrant_settings)
    # except Exception:
    #     logger.exception("Fatal error in pipeline setup()")
    #     raise

    embeddings_path = settings.cache_path / "embeddings"
    dense_encoder = TextEmbedding(model_name=settings.dense_embedding_model, cache_dir = str(embeddings_path))
    app.state.dense_encoder = dense_encoder

    sparse_encoder = SparseTextEmbedding(model_name = settings.sparse_embedding_model, cache_dir = str(embeddings_path))
    app.state.sparse_encoder = sparse_encoder

    reranker = TextCrossEncoder(model_name=settings.reranker_model, cache_dir = str(embeddings_path))
    app.state.reranker = reranker

    client = AsyncQdrantClient(
        host = qdrant_settings.host,
        port = qdrant_settings.port
    )
    app.state.client = client

    context = ComplianceContext(
        client = client,
        dense_encoder = dense_encoder,
        sparse_encoder = sparse_encoder,
        reranker = reranker,
        collection_name = settings.collection_name,
        top_k_dense = settings.top_k_dense,
        top_k_sparse = settings.top_k_sparse,
        top_k_fusion = settings.top_k_fusion,
        top_k_final = settings.top_k_final
        
    )
    app.state.context = context
    graph = ComplianceGraph(url = str(settings.llm_url))
    app.state.engine = graph.compliance_graph
    yield
    logger.info("Shutting down")
    await client.close()

app = FastAPI(title="FDA Regulations", lifespan = lifespan)

@app.post("/query")
async def query_engine(request: Request, body: Query) -> Response:
    """
    Executes a multi-stage RAG pipeline to resolve FDA regulatory queries.

    This endpoint triggers a LangGraph workflow that performs the following:
    1. Retrieval: Searches for relevant FDA citations using hybrid (dense/sparse) search.
    2. Reranking: Filters and prioritizes results based on semantic relevance.
    3. Analysis: Synthesizes a structured response using the retrieved context.

    Args:
        body: User-provided natural language query.

    Returns:
        Response: A JSON object containing the synthesized 'response' and 
                 a list of 'references' used for the analysis.

    Raises:
        HTTPException: 500 error if the LangGraph workflow fails or times out.
    """
    engine = request.app.state.engine    
    try:
        result = await engine.ainvoke(
            {"query": body.query},
            context = app.state.context,
            config = {"recursion_limit": 2000}
        )
        if result:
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