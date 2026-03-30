import importlib
import json
import sys
import types
from datetime import datetime
from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest


def load_main_module(monkeypatch: pytest.MonkeyPatch, crew_mock: Mock, context: str | None = None):
    fake_crew_module = types.ModuleType("latest_ai_development.crew")

    class FakeLatestAiDevelopment:
        def crew(self):
            return crew_mock

    fake_crew_module.LatestAiDevelopment = FakeLatestAiDevelopment
    monkeypatch.setitem(sys.modules, "latest_ai_development.crew", fake_crew_module)

    if context is None:
        monkeypatch.delenv("CONTEXT", raising=False)
    else:
        monkeypatch.setenv("CONTEXT", context)

    sys.modules.pop("latest_ai_development.main", None)
    return importlib.import_module("latest_ai_development.main")


@pytest.mark.parametrize(
    ("raw_context", "expected"),
    [
        (None, ""),
        ("", ""),
        ("   ", ""),
        ("/", ""),
        ("testing", "/testing"),
        ("/testing/", "/testing"),
        (" /nested/path/ ", "/nested/path"),
    ],
)
def test_normalize_context(monkeypatch: pytest.MonkeyPatch, raw_context: str | None, expected: str):
    main = load_main_module(monkeypatch, Mock(), raw_context)
    assert main._normalize_context(raw_context) == expected


def test_health_endpoint_returns_status_and_timestamp(monkeypatch: pytest.MonkeyPatch):
    main = load_main_module(monkeypatch, Mock())
    response = TestClient(main.app).get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    datetime.fromisoformat(response.json()["timestamp"])


def test_context_routes_are_registered_under_context_path(monkeypatch: pytest.MonkeyPatch):
    main = load_main_module(monkeypatch, Mock(), "testing")
    route_paths = {route.path for route in main.app.routes}

    assert "/testing/health" in route_paths
    assert "/testing/ask" in route_paths


def test_ask_endpoint_returns_kickoff_result(monkeypatch: pytest.MonkeyPatch):
    crew_mock = Mock()
    crew_mock.kickoff.return_value = "final report"
    main = load_main_module(monkeypatch, crew_mock)

    response = TestClient(main.app).post("/ask", json={"topic": "CrewAI"})

    assert response.status_code == 200
    assert response.json() == {"result": "final report"}
    crew_mock.kickoff.assert_called_once_with(
        inputs={"topic": "CrewAI", "current_year": str(datetime.now().year)}
    )


def test_ask_endpoint_returns_error_payload_on_failure(monkeypatch: pytest.MonkeyPatch):
    crew_mock = Mock()
    crew_mock.kickoff.side_effect = RuntimeError("boom")
    main = load_main_module(monkeypatch, crew_mock)

    response = TestClient(main.app).post("/ask", json={"topic": "CrewAI"})

    assert response.status_code == 200
    assert "An error occurred while running the crew: boom" in response.json()["error"]


def test_run_with_trigger_returns_kickoff_result(monkeypatch: pytest.MonkeyPatch):
    crew_mock = Mock()
    crew_mock.kickoff.return_value = "triggered"
    main = load_main_module(monkeypatch, crew_mock)
    payload = {"topic": "from trigger", "metadata": {"source": "event"}}
    monkeypatch.setattr(sys, "argv", ["run_with_trigger", json.dumps(payload)])

    result = main.run_with_trigger()

    assert result == "triggered"
    crew_mock.kickoff.assert_called_once_with(
        inputs={
            "crewai_trigger_payload": payload,
            "topic": "",
            "current_year": "",
        }
    )


def test_run_with_trigger_requires_payload(monkeypatch: pytest.MonkeyPatch):
    main = load_main_module(monkeypatch, Mock())
    monkeypatch.setattr(sys, "argv", ["run_with_trigger"])

    with pytest.raises(Exception, match="No trigger payload provided"):
        main.run_with_trigger()


def test_run_with_trigger_rejects_invalid_json(monkeypatch: pytest.MonkeyPatch):
    main = load_main_module(monkeypatch, Mock())
    monkeypatch.setattr(sys, "argv", ["run_with_trigger", "{invalid"])

    with pytest.raises(Exception, match="Invalid JSON payload"):
        main.run_with_trigger()
