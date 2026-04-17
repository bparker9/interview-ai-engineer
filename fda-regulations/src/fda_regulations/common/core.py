import asyncio
import httpx
import logging
import json
import uuid
import polars as pl
from pathlib import Path
from typing import Any, Dict, Set, List, AsyncGenerator
from pydantic import FilePath, HttpUrl, ValidationError, validate_call, ConfigDict
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, SparseVectorParams, Modifier
from fastembed import TextEmbedding, SparseTextEmbedding
from fda_regulations.common.schemas import (
    AppSettings,
    FDAUrl, 
    FDAHeader, 
    FDARequestBody,
    FDARecord,
    FDARecordProcessed,
    NewPath,
    ENDPOINT, 
    FILTERS
)
logger = logging.getLogger(__name__)

@validate_call
async def download_llm(link: HttpUrl, destination: NewPath) -> None:
    """

    """
    try:
        link = str(link)
        logger.info(f"Starting download from {link}. This might take awhile.")
        with httpx.stream("GET", link, follow_redirects=True) as response:
            response.raise_for_status()
            
            with destination.open("wb") as f:
                for chunk in response.iter_bytes(chunk_size=8192):
                    f.write(chunk)
                    
        logger.info(f"Download completed successfully: {destination}")
        
    except httpx.HTTPStatusError as e:
        logger.error(f"Download failed! Status code: {e.response.status_code} for {link}")
        raise
    except Exception as e:
        logger.exception(f"An unexpected error occurred while downloading to {destination}")
        raise

@validate_call
async def fda_client(
    url: FDAUrl,
    header: FDAHeader,
    body: FDARequestBody
) -> Dict[str, Any]:
    """
    Given a specified endpoint, header and payload, 
    returns the result of a POST request to the 
    FDA Data Dashboard API

    Args:
        url: base url and endpoint
        header: request header, including authorization email and api key
        body: content of request body

    Returns:
        API Response in JSON format:
        {
            "statuscode": number,
            "message": string,
            "resultcount": number,
            "result": list
        }
    """
    secret_header = header.model_dump(by_alias = True)
    secret_header["Authorization-Key"] = header.fda_api_key.get_secret_value()
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                url.model_dump(),
                headers = secret_header, 
                json = body.model_dump()
            )
            response.raise_for_status()
            return response.json()

    except httpx.HTTPStatusError as exc:
        logger.error(
            "FDA API returned %s for %s. Response: %s",
            exc.response.status_code,
            exc.request.url,
            exc.response.text
        )
        raise

    except httpx.TimeoutException:
        logger.error("Request to %s timed out after configured limit.", url)
        raise

    except httpx.RequestError as exc:
        logger.error("Network error occurred while reaching %s: %s", url, exc)
        raise

    except Exception:
        logger.exception("Unexpected error processing request to %s", url)
        raise

@validate_call
async def ingest_and_write_raw(
    endpoint: ENDPOINT, 
    filters: FILTERS, 
    destination: FilePath | NewPath
) -> None:
    """
    Requests all records from the specified FDA endpoint that satisfy the filters 
    and appends the retrieved records to a .jsonl file at the destination.

    This function handles pagination automatically by incrementing the start index 
    based on the result count returned by each API response until no more results 
    are available.

    Args:
        endpoint: The FDA Data Dashboard API endpoint to query.
        filters: A dictionary of filters to include in the request body.
        destination: The file path where the JSONL results will be appended.

    Returns:
        None
    """
    loop = asyncio.get_event_loop()
    start = 1
    url = FDAUrl(endpoint = endpoint)
    header = FDAHeader()
    with open(destination, "a", encoding = "utf-8") as f:
        while True:
            body = FDARequestBody(
                filters = filters,
                start = start
            )
            response = await fda_client(url, header, body)
            statuscode = response.get("statuscode")
            if statuscode == 412:
                logger.info(f"No more results for endpoint: {endpoint}")
                break
            elif statuscode == 400:
                numresults = response.get("resultcount")
                if not isinstance(numresults, int | float):
                    logger.error(f"Expected resultcount to be a number. Got {numresults}")
                    raise ValueError("Response with status code 400 had unexpected value in 'resultcount' field.")
                start += numresults
                result = response.get("result")
                if isinstance(result, list):
                    try:
                        lines = "\n".join(json.dumps(r, ensure_ascii = False) for r in result) + "\n"
                    except Exception as e:
                        logger.exception(e) 
                    await loop.run_in_executor(None, f.write, lines)
            else:
                logger.warning(f"Received unexpected status code {statuscode} for {endpoint}. Response: {response}")


@validate_call
async def clean_and_write_processed(input_path: FilePath, output_path: NewPath) -> None:
    """
    Reads a raw JSONL file, cleans the data, and writes processed records to a new file.

    The pipeline performs the following steps:
    1. Iterates through the input file lazily to conserve memory.
    2. Drops records missing essential CFR or description fields.
    3. Deduplicates records using a stable JSON string hash.
    4. Validates data against the FDARecord and FDARecordProcessed Pydantic models.
    5. Generates unique UUIDs and formatted vector text for downstream embedding.
    6. Appends the validated, processed records to the output file incrementally.

    Args:
        input_path: Path to the raw JSONL file.
        output_path: Path where the cleaned JSONL file will be saved.

    Returns:
        None
    """
    seen: Set[str] = set()
    loop = asyncio.get_event_loop()

    with open(output_path, "w", encoding="utf-8") as out_f:
        async for record in read_jsonl_lazy(input_path):

            # Filter out records with null required fields
            # Since vectors are constructed from these fields, we filter out records with missing values
            if any(
                record.get(field) is None
                for field in ("ActCFRNumber", "ShortDescription", "LongDescription")
            ):
                logger.info("Skipping record. One of 'ActCFRNumber', 'ShortDescription', 'LongDescription' missing.")
                continue

            # Deduplicate using a canonical JSON string
            key = json.dumps(record, sort_keys=True)
            if key in seen:
                logger.info("Found duplicate record. Skipping...")
                continue
            seen.add(key)

            # Validate with Pydantic
            try:
                record = FDARecord.model_validate(record)
            except ValidationError:
                raise
                logger.info("Skipping record. Pydantic validation failed.")
                continue

            key_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, key))

            # construct concise serialized vector with reference number, short description and long description 
            vector_text = f"Reference: {record.ActCFRNumber}; Violation: {record.ShortDescription}; Details: {record.LongDescription}"

            try:
                final_model = FDARecordProcessed(id = key_id, record = record, vector_text = vector_text)
            except ValidationError:
                logger.critical("Failed to validate FDARecordProcessed.")
                raise
                
            # Serialize validated record
            validated_json = final_model.model_dump_json()

            # Write incrementally without blocking event loop
            await loop.run_in_executor(None, out_f.write, validated_json + "\n")

@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
async def process_and_upsert(
    client: AsyncQdrantClient,
    collection_name: str,
    batch: List[Dict],
    dense_encoder: TextEmbedding,
    sparse_encoder: SparseTextEmbedding,
    batch_num: int
) -> None:
    """
    Encodes a batch of records into dense and sparse vectors and uploads them to Qdrant.

    The function offloads the CPU-intensive embedding generation to a separate thread
    to prevent blocking the asyncio event loop. Once encoded, the data is structured 
    into Qdrant PointStruct objects and upserted to the specified collection.

    Args:
        client: The AsyncQdrantClient instance for database communication.
        collection_name: Name of the Qdrant collection where data will be stored.
        batch: A list of dictionaries, each containing 'id', 'record', and 'vector_text'.
        dense_encoder: The model used to generate dense embeddings.
        sparse_encoder: The model used to generate sparse embeddings.
        batch_num: The sequence number of the current batch for logging purposes.

    Returns:
        None
    """
    try:
        texts = [r["vector_text"] for r in batch]
        
        # run in a thread to avoid blocking the event loop
        d_vecs = await asyncio.to_thread(lambda: list(dense_encoder.embed(texts)))
        s_vecs = await asyncio.to_thread(lambda: list(sparse_encoder.embed(texts)))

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

        # upload to Qdrant
        await client.upsert(collection_name=collection_name, points=points)
        logger.info(f"Successfully uploaded batch {batch_num} ({len(points)} records)")
    
    except Exception as e:
        logger.error(f"Failed to process batch {batch_num}: {str(e)}", exc_info=True)

@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
async def collection_exists(
    client: AsyncQdrantClient,
    collection_name: str
) -> bool:
    """
    Checks if a collection exists and contains data.

    Args:
        client: The asynchronous Qdrant client instance.
        collection_name: Name of the collection to verify.

    Returns:
        True if the collection exists and has at least one point; 
        False if it does not exist or is empty.
    """

    # check if collection exists 
    exists = await client.collection_exists(collection_name=collection_name)
    
    if exists:
        info = await client.get_collection(collection_name=collection_name)
        is_empty = (info.points_count == 0)
    else:
        is_empty = False

    # consider collection nonexistent if it is gone or has no data
    if exists and not is_empty:
        logger.info(f"Collection {collection_name} already populated. Skipping ingestion.")
        return True
    return False

@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
async def run_ingestion(
    client: AsyncQdrantClient,
    dense_encoder: TextEmbedding, 
    sparse_encoder: SparseTextEmbedding,
    data_path: FilePath | NewPath,
    collection_name: str,
    batch_size: int = 10
) -> None:
    """
    Orchestrates the asynchronous pipeline for data ingestion into Qdrant.

    This function reads a JSONL dataset, manages Qdrant client initialization 
    based on the provided settings, and ensures the target collection is 
    configured with both dense and sparse vector support. It processes records 
    in batches to optimize performance and memory usage.

    Args:
        client: The active AsyncQdrantClient instance
        dense_encoder: Model instance used for dense vector generation.
        sparse_encoder: Model instance used for sparse vector generation.
        data_path: Path to the source JSONL dataset.
        collection_name: Name of the target Qdrant collection.
        batch_size: Number of records to process per upsert. Defaults to 10.
        
    Returns:
        None
    """

    logger.info("Starting async ingestion")

    # if not os.path.exists(data_path):
    #     logger.critical(f"Data file not found at {data_path}")
    #     await client.close()
    #     return

    embedding_size = dense_encoder.embedding_size # 384

    if not await client.collection_exists(collection_name):
        logger.info(f"Creating collection: {collection_name}")
        await client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": VectorParams(size = embedding_size, distance=Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    modifier=Modifier.IDF,
                )
            }
        )

    current_batch = []
    total_processed = 0
    batch_count = 0

    with open(data_path, "r") as f:
        for line_idx, line in enumerate(f):
            if not line.strip(): continue
            
            try:
                record = json.loads(line)
                if not all(k in record for k in ["id", "vector_text", "record"]):
                    continue
                
                current_batch.append(record)

                if len(current_batch) >= batch_size:
                    batch_count += 1
                    await process_and_upsert(client, collection_name, current_batch, dense_encoder, sparse_encoder, batch_count)
                    total_processed += len(current_batch)
                    current_batch = [] 

            except json.JSONDecodeError:
                logger.error(f"Malformed JSON at line {line_idx}.")

        # upsert any final remaining records 
        if current_batch:
            batch_count += 1
            await process_and_upsert(client, collection_name, current_batch, dense_encoder, sparse_encoder, batch_count)
            total_processed += len(current_batch)

    logger.info(f"Ingestion complete. Total: {total_processed}")
    await client.close()

@validate_call
async def read_jsonl_lazy(path: FilePath) -> AsyncGenerator[Dict, None]:
    """
    Lazily reads a JSONL file and yields one parsed record at a time.

    The function avoids loading the entire file into memory by iterating
    line-by-line. JSON parsing is executed in a thread pool to prevent
    blocking the event loop.

    Args:
        path: source jsonl filepath

    Yields:
        Parsed JSON objects as dictionaries.
    """
    loop = asyncio.get_event_loop()

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            record = await loop.run_in_executor(None, json.loads, line)
            yield record

@validate_call
def is_valid_jsonl(file_path: FilePath | NewPath, min_records: int = 2) -> bool:
    """
    Checks if a JSONL file exists and contains a minimum number of records.

    Args:
        file_path: The path to the .jsonl file to check.
        min_records: The minimum number of non-empty lines required. Defaults to 2.

    Returns:
        bool: True if the file exists and meets the record count, False otherwise.
    """
    path = Path(file_path)

    if not path.is_file():
        return False

    count = 0
    try:
        with path.open('r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    count += 1
                    if count >= min_records:
                        return True
    except (IOError, OSError):
        return False

    return False

@validate_call
def generate_summary_stats(jsonl_input: FilePath, md_output: NewPath):
    """
    Generates a memory-efficient summary report from a large JSONL file and saves it as Markdown.

    Uses Polars lazy streaming to compute dataset-level statistics without loading
    the full dataset into memory.

    Args:
        jsonl_input: Path to input JSONL file (expects nested 'record' struct).
        md_output: Path to output Markdown report.

    Returns:
        None
    """

    lf = pl.scan_ndjson(str(jsonl_input))

    record = pl.col("record")

    country = record.struct.field("CountryName")
    state = record.struct.field("State")
    fiscal_year = record.struct.field("FiscalYear").cast(pl.Int32, strict=False)
    legal_name = record.struct.field("LegalName")
    cfr = record.struct.field("ActCFRNumber")

    # core summary stats 
    summary_stats = lf.select([
        pl.len().alias("Total Records"),
        country.n_unique().alias("Unique Countries"),
        state.n_unique().alias("Unique States"),
        fiscal_year.n_unique().alias("Years"),
        legal_name.n_unique().alias("Unique Firms"),
        pl.col("vector_text").str.len_chars().mean().round(0).alias("Avg Vector Char Length"),
    ]).collect(streaming=True)

    # Top 5 CFR citations
    top_cfr = (
        lf.group_by(cfr.alias("CFR Code"))
        .len()
        .sort("len", descending=True)
        .head(5)
        .collect(streaming=True)
    )

    # top 5 companies by citation count
    top_companies = (
        lf.group_by(legal_name.alias("Company"))
        .len()
        .sort("len", descending=True)
        .head(5)
        .collect(streaming=True)
    )

    #Top 5 states 
    top_states = (
        lf.group_by(state.alias("State"))
        .len()
        .sort("len", descending=True)
        .head(5)
        .collect(streaming=True)
    )

    # Top 5 countries 
    top_countries = (
        lf.group_by(country.alias("Country"))
        .len()
        .sort("len", descending=True)
        .head(5)
        .collect(streaming=True)
    )

    # Violations per year
    violations_per_year = (
        lf.group_by(fiscal_year.alias("Year"))
        .len()
        .sort("Year")
        .collect(streaming=True)
    )

    with open(md_output, "w") as f:
        f.write("# Inspections Citations Dataset Summary\n\n")

        f.write("## Overview Metrics\n")
        f.write(summary_stats.to_pandas().to_markdown(index=False))

        f.write("\n\n## Top 5 Companies\n")
        f.write(top_companies.to_pandas().to_markdown(index=False))

        f.write("\n\n## Top 5 CFR Citations\n")
        f.write(top_cfr.to_pandas().to_markdown(index=False))

        f.write("\n\n## Top 5 States\n")
        f.write(top_states.to_pandas().to_markdown(index=False))

        f.write("\n\n## Top 5 Countries\n")
        f.write(top_countries.to_pandas().to_markdown(index=False))

        f.write("\n\n## Violations Per Year\n")
        f.write(violations_per_year.to_pandas().to_markdown(index=False))

    logger.info(f"Report successfully saved to {md_output}")