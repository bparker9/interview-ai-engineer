import sys
import asyncio
import logging
from urllib.parse import urlparse
from pathlib import Path, PurePosixPath
from pydantic import validate_call
from fastembed import TextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import AsyncQdrantClient
from fda_regulations.common.schemas import AppSettings, QdrantSettings
from fda_regulations.common.core import (
    download_llm,
    is_valid_jsonl,
    ingest_and_write_raw,
    clean_and_write_processed,
    generate_summary_stats,
    collection_exists,
    run_ingestion
)
logger = logging.getLogger(__name__)

@validate_call
async def setup(settings: AppSettings, qdrant_settings: QdrantSettings, validating: bool = False) -> None:
    """
    Orchestrates the environment validation and data ingestion pipeline.

    This function ensures all required directory structures exist and manages 
    the lifecycle of the application's data dependencies, including the LLM 
    model (GGUF), raw FDA dataset, and Qdrant vector collection.

    If run in 'validating' mode, the function acts as a fail-fast gatekeeper—
    it checks for the existence of required assets and exits the process 
    if any are missing, rather than attempting to download or ingest them.

    Args:
        settings: Application-wide configuration including paths and download URLs.
        qdrant_settings: Connection parameters for the Qdrant vector database.
        validating: If True, exits with an error code if required data/models 
            are missing. If False (default), attempts to download/ingest 
            missing data.

    Raises:
        SystemExit: If `validating` is True and required files or database 
            collections are missing.
        Exception: For fatal errors during the ingestion or cleaning process.
    """

    # Download the LLM to (default = ./data/cache/llms/) if it doesn't exist
    settings.data_path.mkdir(parents = True, exist_ok = True)
    settings.cache_path.mkdir(parents = True, exist_ok = True)
    llms_path = settings.cache_path / "llms"
    llms_path.mkdir(parents = True, exist_ok = True)
    llm_dest = Path(llms_path) / PurePosixPath(urlparse(str(settings.llm_download_link)).path).name
    if not llm_dest.exists():
        if validating:
            logger.error("GGUF model file does not exist! Please run the 'ingest' profile before 'docker compose up'.")
            sys.exit(1)
        await download_llm(settings.llm_download_link, llm_dest)
    else:
        logger.info(f"File already exists at {llm_dest}. Skipping download.")

    # Retrieve the raw data from the FDA API and save to (default = ./data/dataset/raw/) if it doesn't exist 
    raw_dest = Path(settings.data_path) / "raw"
    raw_dest.mkdir(parents = True, exist_ok = True)
    raw_data_file = raw_dest / f"{settings.collection_name}.jsonl"
    is_raw_ready = await asyncio.to_thread(is_valid_jsonl, raw_data_file)
    if not is_raw_ready:
        await ingest_and_write_raw(
            "inspections_citations",
            {
                "InspectionEndDateFrom": ["2020-01-01"],
                "ProgramArea": ["Drugs"]
            },
            raw_data_file
        )
    else:
        logger.info("Raw data file already exists. Skipping FDA API requests...")

    # Read the raw data, clean/process it, and write it to (default = ./data/dataset/processed)
    processed_dest = settings.data_path / "processed"
    processed_dest.mkdir(parents = True, exist_ok = True)
    processed_data_file = processed_dest / f"{settings.collection_name}.jsonl"
    is_processed_ready = await asyncio.to_thread(is_valid_jsonl, processed_data_file)
    if not is_processed_ready:
        await clean_and_write_processed(
            raw_data_file,
            processed_data_file
        )
    else:
        logger.info("Processed data file already exists. Skipping data cleaning...")

    # Read processed data, generate summary stats, and write STATS.md to ./data/dataset
    stats_file = settings.data_path / "STATS.md"
    if not stats_file.exists():
        await asyncio.to_thread(generate_summary_stats, processed_data_file, stats_file)
    else:
        logger.info("Summary stats file already exists. Skipping stats generation...")

    # Vectorize the serialized vector for each record as sparse and dense embeddings
    # and upload these vectors + the original record to Qdrant (if qdrant collection is empty or not created)
    client = None
    dense_encoder, sparse_encoder, reranker = None, None, None
    embeddings_path = settings.cache_path / "embeddings"
    embeddings_path.mkdir(parents = True, exist_ok = True) 
    try:
        qdrant_path = settings.data_path / "qdrant" / "storage"
        qdrant_path.mkdir(parents = True, exist_ok = True)
        client = AsyncQdrantClient(host = qdrant_settings.host, port = qdrant_settings.port)
        exists = await collection_exists(client, settings.collection_name)
        if not exists:
            if validating:
                logger.error("The Qdrant dataset collection does not exist! Please run the 'ingest' profile before 'docker compose up'.")
                sys.exit(1)
            dense_encoder = TextEmbedding(model_name = settings.dense_embedding_model, cache_dir = str(embeddings_path))
            sparse_encoder = SparseTextEmbedding(model_name = settings.sparse_embedding_model, cache_dir = str(embeddings_path))
            await run_ingestion(client, dense_encoder, sparse_encoder, processed_data_file, settings.collection_name)
        reranker = TextCrossEncoder(model_name=settings.reranker_model, cache_dir = str(embeddings_path))
    except Exception as e:
        logger.exception(f"Fatal error during ingestion pipeline: {e}")
        raise  

    finally:
        if client is not None:
            logger.info("Closing client")
            await client.close()
        del dense_encoder
        del sparse_encoder
        del reranker

async def main():
    settings = AppSettings()
    qdrant_settings = QdrantSettings()

    # if "validate" is passed as an arg, we sys.exit(1) instead of processing/downloading 
    # whenever something (llm weights, qdrant store) is missing. 
    # This is useful for validation upon main application startup
    
    is_validating = "validate" in sys.argv
    if is_validating:
        logger.info("Running setup in VALIDATION mode...")
    await setup(settings, qdrant_settings, validating=is_validating)
    if is_validating:
        logger.info("Validation successful. Environment is ready.")
        sys.exit(0)

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s (line %(lineno)d): %(message)s",
        handlers=[logging.StreamHandler()],
    )
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logging.warning("Shutdown requested (KeyboardInterrupt)")
    except Exception:
        logging.exception("Fatal error in pipeline main()")
        raise