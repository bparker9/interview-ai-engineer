import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock
from fda_regulations.app.app import app

@pytest.mark.asyncio
async def test_query_engine_success():
    mock_engine = AsyncMock()
    mock_engine.ainvoke.return_value = {
        "response": "According to FDA 21 CFR...",
        "final": [
            {"text": "Reference 1"},
            {"text": "Reference 2"}
        ]
    }
    
    app.state.engine = mock_engine
    app.state.context = MagicMock() 

    transport = ASGITransport(app=app)
    async with AsyncClient(transport = transport, base_url="http://test") as ac:
        payload = {"query": "What are the rules for sterilization?"}
        response = await ac.post("/query", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert "response" in data
    assert any("Reference 1" in str(ref) for ref in data["references"])
    mock_engine.ainvoke.assert_awaited_once()

@pytest.mark.asyncio
async def test_query_engine_failure():
    mock_engine = AsyncMock()
    mock_engine.ainvoke.side_effect = Exception("Vector DB timeout")
    
    app.state.engine = mock_engine
    app.state.context = MagicMock()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport = transport, base_url="http://test") as ac:
        response = await ac.post("/query", json={"query": "fail"})

    assert response.status_code == 500
    assert response.json()["detail"] == "An error occurred during analysis."
