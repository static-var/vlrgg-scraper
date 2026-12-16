import importlib
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic_ai import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from app import i18n
from app.core.config import settings


def _app_with_current_settings() -> FastAPI:
    import app.api.v1.api as api_module

    importlib.reload(api_module)
    app = FastAPI()
    app.middleware("http")(i18n.localize_response)
    app.include_router(api_module.router, prefix="/api/v1")
    return app


def test_ask_answers_when_configured(monkeypatch, http_response):
    monkeypatch.setattr(settings, "LLM_API_KEY", "key")
    monkeypatch.setattr(settings, "LLM_RATE_LIMIT_ENABLED", False)
    monkeypatch.setattr(settings, "ENABLE_CACHE", False)
    app = _app_with_current_settings()

    from app.api import deps

    def respond(messages, info):
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("match_players", {"match_id": "12345"})])
        result = next(part for message in messages for part in message.parts if isinstance(part, ToolReturnPart))
        choices = result.content["available_cards"]
        ref = next(key for key, label in choices.items() if label.startswith("player_stats Lotus"))
        player = next(key for key, label in choices.items() if label.startswith("player Kinguyen"))
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {
                        "kind": "structured",
                        "answer": "Kinguyen had 29 kills on Lotus.",
                        "answer_contains_spoilers": False,
                        "items": [{"kind": "card", "ref": ref}],
                        "follow_ups": ["Why did Team B lose 1–2?", {"kind": "stats", "ref": player}],
                    },
                )
            ]
        )

    app.dependency_overrides[deps.get_redis_client] = lambda: None
    page = http_response(
        "https://www.vlr.gg/12345", Path(__file__).with_name("fixtures").joinpath("match_12345.html").read_bytes()
    )
    with (
        patch("app.agent.runner._configured_model", return_value=FunctionModel(respond)),
        patch("httpx2.AsyncClient.get", return_value=page),
    ):
        response = TestClient(app).post(
            "/api/v1/ask/",
            json={"query": "How did Kinguyen do on Lotus in match 12345?"},
            headers={"Accept-Language": "de-DE"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Kinguyen had 29 kills on Lotus."
    assert body["answer_contains_spoilers"]
    components = body["messages"][1]["updateComponents"]["components"]
    (question,) = [node["question"] for node in components if node["component"] == "FollowUp"]
    assert "Spielerstatistiken" in question and "Kinguyen" in question
    table = next(node for node in components if node["component"] == "PlayerStats")
    stats = body["data"][table["ref"]]
    assert stats["match_id"] == "12345"
    first = stats["rows"][0]
    assert (first["player"]["id"], first["map"], first["kills"]) == ("2114", "Lotus", 29)


def test_ask_is_unavailable_without_a_key(monkeypatch):
    monkeypatch.setattr("app.core.config.settings.LLM_API_KEY", None, raising=False)

    response = TestClient(_app_with_current_settings()).post("/api/v1/ask", json={"query": "x"})

    assert response.status_code == 404
