import httpx
import logging
from typing import Any, Dict
from fda_regulations.schemas import FDAUrl, FDAHeader, FDARequestBody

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