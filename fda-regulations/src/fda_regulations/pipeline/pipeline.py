import asyncio
import logging
from pathlib import Path
from fastembed import TextEmbedding, SparseTextEmbedding
from qdrant_client import AsyncQdrantClient
from fda_regulations.common.core import (
    ingest_and_write_raw, 
    clean_and_write_processed, 
    is_valid_jsonl,
    generate_summary_stats,
    run_ingestion,
    collection_exists
)
from fda_regulations.common.schemas import QdrantSettings, AppSettings

logger = logging.getLogger(__name__)

async def main() -> None:
    """
    1. Requests records from the past 5 years with product type == "Drugs" from the  
    "inspections_citations" endpoint of the FDA Data Dashboard API and writes the records to jsonl
    located in ../data/raw/

    2. Filters out invalid data, including duplicates, missing critical fields, etc. and 
    writes remaining records to jsonl located in ../data/processed/ 

    3. Generates summary stats and writes to ../data/STATS.MD

    4. Populates a collection in Qdrant db with sparse and dense vectors 
    located in path = ../data/qdrant/storage

    """
    settings = AppSettings()

    raw_dest = Path(settings.data_path) / "raw"
    raw_dest.mkdir(parents = True, exist_ok = True)
    raw_data_file = raw_dest / "inspections_citations.jsonl"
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
    processed_dest = settings.data_path / "processed"
    processed_dest.mkdir(parents = True, exist_ok = True)
    processed_data_file = processed_dest / "inspections_citations.jsonl"
    is_processed_ready = await asyncio.to_thread(is_valid_jsonl, processed_data_file)
    if not is_processed_ready:
        await clean_and_write_processed(
            raw_data_file,
            processed_data_file
        )
    else:
        logger.info("Processed data file already exists. Skipping data cleaning...")
    stats_file = settings.data_path / "STATS.md"
    if not stats_file.exists():
        await asyncio.to_thread(generate_summary_stats, processed_data_file, stats_file)
    else:
        logger.info("Summary stats file already exists. Skipping stats generation...")
    try:
        qdrant_path = settings.data_path / "qdrant" / "storage"
        qdrant_path.mkdir(parents = True, exist_ok = True)
        collection_name = "inspections_citations"
        qdrant_settings = QdrantSettings()
        client = AsyncQdrantClient(host = qdrant_settings.host, port = qdrant_settings.port)
        exists = await collection_exists(client, collection_name)
        if not exists:
            dense_encoder = TextEmbedding(model_name = "BAAI/bge-small-en-v1.5")
            sparse_encoder = SparseTextEmbedding(model_name ="prithivida/Splade_PP_en_v1")
            await run_ingestion(client, dense_encoder, sparse_encoder, processed_data_file, collection_name)

    finally:
        logger.info("Closing client")
        await client.close()


if __name__ == "__main__":
    logging_cfg = {
        "level": logging.INFO,
        "format": "%(asctime)s [%(levelname)s] %(name)s (line %(lineno)d): %(message)s",
        "handlers": [logging.StreamHandler()]
    }
    logging.basicConfig(**logging_cfg)
    asyncio.run(main())