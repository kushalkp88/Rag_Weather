# tests/test_weather_api.py
import pytest
from unittest.mock import patch
from neuradynamics.agents.graph import SimpleGraph

@patch("src.langgraph_pipeline.requests.get")
def test_weather_node_success(mock_get):
    mock_resp = mock_get.return_value
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "name": "Bengaluru",
        "sys": {"country": "IN"},
        "main": {"temp": 28.5, "feels_like": 29.0},
        "weather": [{"description": "clear sky"}]
    }
    g = SimpleGraph()
    res = g.weather_node("Bengaluru")
    assert "location" in res and "temp_c" in res

@patch("src.langgraph_pipeline.requests.get")
def test_weather_node_http_error(mock_get):
    mock_resp = mock_get.return_value
    mock_resp.raise_for_status.side_effect = Exception("HTTP error")
    g = SimpleGraph()
    with pytest.raises(Exception):
        g.weather_node("Nowhere")
