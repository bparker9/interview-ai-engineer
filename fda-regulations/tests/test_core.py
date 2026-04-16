import pytest
import json
from fda_regulations.common.core import (
    is_valid_jsonl,
    read_jsonl_lazy,
)

# fda_regulations.common.core:read_json_lazy

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

@pytest.mark.asyncio
async def test_reads_all_records(tmp_path):
    p = tmp_path / "data.jsonl"

    expected = [
        {"a": 1},
        {"b": 2},
        {"c": 3},
    ]
    
    write_jsonl(p, expected)

    results = [item async for item in read_jsonl_lazy(p)]

    assert results == expected


# fda_regulations.common.core:is_valid_jsonl

def test_returns_true_when_min_records_met(tmp_path):
    p = tmp_path / "data.jsonl"

    write_jsonl(p, [{"a": 1}, {"b": 2}])

    assert is_valid_jsonl(p, min_records=2) is True


def test_returns_false_when_insufficient_records(tmp_path):
    p = tmp_path / "data.jsonl"

    write_jsonl(p, [{"a": 1}])

    assert is_valid_jsonl(p, min_records=2) is False


def test_returns_false_when_file_missing(tmp_path):
    p = tmp_path / "missing.jsonl"

    assert is_valid_jsonl(p) is False


def test_ignores_empty_lines(tmp_path):
    p = tmp_path / "data.jsonl"

    # simulate sparse JSONL with blank lines
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n")
        f.write("\n")
        f.write('{"a": 1}\n')
        f.write("\n")

    assert is_valid_jsonl(p, min_records=1) is True
