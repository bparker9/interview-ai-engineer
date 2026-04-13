import os
import asyncio
import logging
import json
from typing import List, Dict
from fastapi import FastAPI, Request, HTTPException
from contextlib import asynccontextmanager
from qdrant_client import QdrantClient, AsyncQdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, SparseVectorParams, Modifier
from fastembed import TextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from fda_regulations.app.graph import ComplianceContext, ComplianceGraph
from fda_regulations.app.settings import AppSettings, Query

logging_cfg = {
    "level": logging.INFO,
    "format": "%(asctime)s [%(levelname)s] %(name)s (line %(lineno)d): %(message)s",
    "handlers": [logging.StreamHandler()]
}
logging.basicConfig(**logging_cfg)

logger = logging.getLogger(__name__)

def process_and_upsert(
    client: QdrantClient,
    collection_name: str,
    batch: List[Dict],
    dense_encoder: TextEmbedding,
    sparse_encoder: SparseTextEmbedding,
    batch_num: int
) -> None:
    """
    Transforms a batch of raw records into vector embeddings and upserts them to Qdrant.

    This function handles the conversion of text to dense and sparse vectors, 
    constructs the Qdrant PointStructs, and performs the synchronous upload.

    Args:
        client: An initialized QdrantClient instance.
        collection_name: The name of the target collection in Qdrant.
        batch: A list of dictionaries containing 'id', 'vector_text', and 'record'.
        dense_encoder: The model used to generate dense embeddings.
        sparse_encoder: The model used to generate sparse embeddings.
        batch_num: The current batch index (used for logging and tracking).

    Raises:
        Exception: Captures and logs any errors during embedding or the upsert process.
    """
    try:
        texts = [r["vector_text"] for r in batch]
        
        d_vecs = list(dense_encoder.embed(texts))
        s_vecs = list(sparse_encoder.embed(texts))

        points = [
            PointStruct(
                id=r["id"],
                vector={
                    "dense": dv.tolist(), 
                    "sparse": {
                        "indices": sv.indices.tolist(),
                        "values": sv.values.tolist()
                    }
                },
                payload=r["record"]
            )
            for r, dv, sv in zip(batch, d_vecs, s_vecs)
        ]

        # Perform the upload
        client.upsert(collection_name=collection_name, points=points)
        logger.info(f"Successfully uploaded batch {batch_num} ({len(points)} records)")
    
    except Exception as e:
        logger.error(f"Failed to process batch {batch_num}: {str(e)}", exc_info=True)
        # raise

def run_ingestion(
    dense_encoder: TextEmbedding, 
    sparse_encoder: SparseTextEmbedding, 
    settings: AppSettings
) -> None:
    """
    Synchronous blocking logic for reading, embedding, and upserting.
    This runs entirely inside a worker thread to keep the event loop free.

    Args: 
        client: qdrant client
        collection_name: designated name of qdrant collection
        data_path: path to jsonl file
    """
    logger.info("running ingestion")

    qdrant_host = os.getenv("QDRANT_HOST", settings.qdrant_host)
    data_path = os.getenv("DATA_PATH", settings.data_path)
    collection_name = os.getenv("COLLECTION_NAME", settings.collection_name)
    client = QdrantClient(host=qdrant_host, port=6333, timeout = 60)

    if not os.path.exists(data_path):
        logger.critical(f"Data file not found at {data_path}")
        return

    batch_size = 10
    current_batch = []
    total_processed = 0
    batch_count = 0

    with open(data_path, "r") as f:
        for line_idx, line in enumerate(f):
            if not line.strip():
                continue
            
            try:
                record = json.loads(line)
                
                # Check required keys immediately
                if not all(k in record for k in ["id", "vector_text", "record"]):
                    logger.warning(f"Line {line_idx} missing keys. Skipping.")
                    continue
                
                current_batch.append(record)

                if len(current_batch) >= batch_size:
                    batch_count += 1
                    process_and_upsert(client, collection_name, current_batch, dense_encoder, sparse_encoder, batch_count)
                    total_processed += len(current_batch)
                    del current_batch
                    current_batch = [] 

            except json.JSONDecodeError:
                logger.error(f"Malformed JSON at line {line_idx}. Skipping.")

        # Handle the final partial batch
        if current_batch:
            batch_count += 1
            process_and_upsert(client, collection_name, current_batch, dense_encoder, sparse_encoder, batch_count)
            total_processed += len(current_batch)

    logger.info(f"Ingestion complete. Total records processed: {total_processed}")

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
    qdrant_host = os.getenv("QDRANT_HOST", settings.qdrant_host)
    data_path = os.getenv("DATA_PATH", settings.data_path)
    collection_name = os.getenv("COLLECTION_NAME", settings.collection_name)

    dense_encoder = TextEmbedding(model_name=settings.dense_embedding_model)
    app.state.dense_encoder = dense_encoder

    sparse_encoder = SparseTextEmbedding(model_name = settings.sparse_embedding_model)
    app.state.sparse_encoder = sparse_encoder

    reranker = TextCrossEncoder(model_name=settings.reranker_model)
    app.state.reranker = reranker
    context = ComplianceContext(
        client = AsyncQdrantClient(
            host = os.getenv("QDRANT_HOST", settings.qdrant_host), 
            port = os.getenv("QDRANT_PORT", settings.qdrant_port),
        ),
        dense_encoder = dense_encoder,
        sparse_encoder = sparse_encoder,
        reranker = reranker,
        collection_name = collection_name
        
    )
    app.state.context = context
    graph = ComplianceGraph(url = os.getenv("LLM_URL", settings.llm_url))
    app.state.engine = graph.compliance_graph

    client = QdrantClient(host=qdrant_host, port=6333)    
    if client.collection_exists(collection_name):
        logger.info(f"Removing existing collection: {collection_name}")
        client.delete_collection(collection_name)
    logger.info(f"Creating collection: {collection_name}")
    client.create_collection(
        collection_name=collection_name,
        vectors_config={"dense": VectorParams(size=384, distance=Distance.COSINE)},
        sparse_vectors_config={
            "sparse": SparseVectorParams(
                modifier=Modifier.IDF,
            )
        }
    )
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, run_ingestion, dense_encoder, sparse_encoder, settings)
    yield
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
        
        return result
        
    except Exception as e:
        logger.error(f"Workflow execution failed: {e}")
        raise HTTPException(
            status_code=500, 
            detail="An error occurred during analysis."
        )