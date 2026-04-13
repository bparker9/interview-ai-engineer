import asyncio
import httpx
import logging
import json
import uuid
from pathlib import Path
from typing import Any, Dict, Set, AsyncGenerator
from pydantic import FilePath, ValidationError
from fda_regulations.schemas import (
    FDAUrl, 
    FDAHeader, 
    FDARequestBody,
    FDARecord,
    FDARecordProcessed,
    ENDPOINT, 
    FILTERS
)
logger = logging.getLogger(__name__)

async def client(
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


async def ingest_and_write_raw(endpoint: ENDPOINT, filters: FILTERS, destination: FilePath) -> None:
    """
    Requests all records from {endpoint} that satisfy {filters} and appends the 
    retrieved records to {endpoint}.jsonl inside {destination}

    Args:
        endpoint: the FDA Data Dashboard API endpoint
        filters: filters to include in the request body
        destination: path to a directory where results will be saved
    Returns:
        None
    """
    loop = asyncio.get_event_loop()
    start = 1
    url = FDAUrl(endpoint = endpoint)
    header = FDAHeader()
    with open(destination / f"{endpoint}.jsonl", "a", encoding = "utf-8") as f:
        while True:
            body = FDARequestBody(
                filters = filters,
                start = start
            )
            response = await client(url, header, body)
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


async def clean_and_write_processed(endpoint: ENDPOINT, input_path: FilePath, output_path: FilePath) -> None:
    """
    Processes a JSONL file with the following pipeline:

    1. Lazily reads records from the input file.
    2. Filters out records where required fields are null.
    3. Removes duplicate records based on a stable JSON serialization.
    4. Validates records against a Pydantic model.
    5. Serializes validated records back to JSON.
    6. Writes results incrementally to an output JSONL file.

    Invalid or malformed records are silently skipped.

    Returns:
        None
    """
    seen: Set[str] = set()
    loop = asyncio.get_event_loop()

    # resolve input and output file names using endpoint name
    if not isinstance(output_path, Path):
        output_path = Path(output_path)
    output_file = output_path / f"{endpoint}.jsonl"
    if not isinstance(input_path, Path):
        input_path = Path(input_path)
    input_file = input_path / f"{endpoint}.jsonl"

    with open(output_file, "w", encoding="utf-8") as out_f:
        async for record in read_jsonl_lazy(input_file):

            # Filter out records with null required fields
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
                record = FDARecord(**record)
            except ValidationError:
                raise
                logger.info("Skipping record. Pydantic validation failed.")
                continue

            key_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, key))
            vector_text = f"Reference: {record.ActCFRNumber}; Violation: {record.ShortDescription}; Details: {record.LongDescription}"

            try:
                final_model = FDARecordProcessed(id = key_id, record = record, vector_text = vector_text)
            except ValidationError:
                raise
                logger.critical("Failed to validate FDARecordProcessed.")
            # Serialize validated record
            validated_json = final_model.model_dump_json()

            # Write incrementally without blocking event loop
            await loop.run_in_executor(None, out_f.write, validated_json + "\n")