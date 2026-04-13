import asyncio
import logging
from pathlib import Path
from fda_regulations.client import ingest_and_write_raw, clean_and_write_processed

async def main() -> None:
    """
    Requests records from the past 5 years with product type == "Drugs" from the  
    "inspections_citations" endpoint of the FDA Data Dashboard API and writes the records to jsonl

    Args:
    """
    await ingest_and_write_raw(
        "inspections_citations",
        {
            "InspectionEndDateFrom": ["2021-04-11"],
            "ProgramArea": ["Drugs"]
        },
        Path(__file__).parent.parent / "data" / "raw"
    )
    await clean_and_write_processed(
        "inspections_citations",
        Path(__file__).parent.parent / "data" / "raw",
        Path(__file__).parent.parent / "data" / "processed"
    )

if __name__ == "__main__":
    logging_cfg = {
        "level": logging.INFO,
        "format": "%(asctime)s [%(levelname)s] %(name)s (line %(lineno)d): %(message)s",
        "handlers": [logging.StreamHandler()]
    }
    logging.basicConfig(**logging_cfg)
    asyncio.run(main())