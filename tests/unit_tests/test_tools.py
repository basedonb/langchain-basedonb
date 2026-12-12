"""Unit tests that run without network access (httpx.MockTransport)."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import ValidationError

from langchain_basedonb import (
    BasedOnBClient,
    BasedOnBError,
    BasedOnBScrapeResults,
    BasedOnBSubmitScrape,
    BasedOnBToolkit,
)
from langchain_basedonb.tools import SubmitScrapeInput

JOB = {
    "id": "6f1c1b2e-1111-4c4c-9a9a-000000000001",
    "query": "dentist",
    "queries": ["dentist"],
    "city": "Valencia",
    "country": "ES",
    "target_leads": 50,
    "leads_found": 0,
    "credits_charged": 0,
    "status": "pending",
    "created_at": "2026-12-10T10:00:00Z",
}


def _client(handler) -> BasedOnBClient:
    return BasedOnBClient(
        api_key="bdb_live_test",
        base_url="https://example.test/api/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_submit_scrape_sends_expected_request() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["Authorization"]
        seen["idem"] = request.headers.get("Idempotency-Key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(202, json=JOB)

    tool = BasedOnBSubmitScrape(client=_client(handler))
    out = tool.invoke(
        {
            "queries": ["dentist"],
            "country": "ES",
            "city": "Valencia",
            "target_leads": 50,
            "idempotency_key": "abc",
        }
    )

    assert seen["method"] == "POST"
    assert seen["url"] == "https://example.test/api/v1/scrapes"
    assert seen["auth"] == "Bearer bdb_live_test"
    assert seen["idem"] == "abc"
    assert seen["body"] == {
        "queries": ["dentist"],
        "target_leads": 50,
        "country": "ES",
        "city": "Valencia",
    }
    assert json.loads(out)["id"] == JOB["id"]


def test_results_passes_limit_and_cursor() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["params"] = dict(request.url.params)
        return httpx.Response(
            200,
            json={
                "id": JOB["id"],
                "status": "done",
                "results": [{"place_id": "p1", "enrich_status": "done", "email_enrich_status": "done"}],
                "page": {"limit": 10, "next_cursor": None, "has_more": False, "total": 1},
            },
        )

    tool = BasedOnBScrapeResults(client=_client(handler))
    out = json.loads(tool.invoke({"scrape_id": JOB["id"], "limit": 10, "cursor": "c1"}))

    assert seen["path"] == f"/api/v1/scrapes/{JOB['id']}/results"
    assert seen["params"] == {"limit": "10", "cursor": "c1"}
    assert out["results"][0]["place_id"] == "p1"


def test_api_error_is_returned_to_the_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            402,
            json={"error": {"code": "quota_exceeded", "message": "Not enough credits."}},
        )

    tool = BasedOnBSubmitScrape(client=_client(handler))
    out = tool.invoke({"queries": ["dentist"], "country": "ES", "target_leads": 10})

    assert "HTTP 402" in out
    assert "quota_exceeded" in out
    assert "Not enough credits." in out


def test_client_raises_typed_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "30"},
            json={"error": {"code": "rate_limited", "message": "Slow down."}},
        )

    with pytest.raises(BasedOnBError) as info:
        _client(handler).get_credits()
    assert info.value.status_code == 429
    assert info.value.code == "rate_limited"
    assert info.value.retry_after == "30"


def test_submit_requires_an_area() -> None:
    with pytest.raises(ValidationError):
        SubmitScrapeInput(queries=["dentist"], target_leads=5)


def test_custom_geo_must_be_a_polygon() -> None:
    with pytest.raises(ValidationError):
        SubmitScrapeInput(
            queries=["dentist"],
            target_leads=5,
            custom_geo={"type": "Point", "coordinates": [0, 0]},
        )


def test_target_leads_bounds() -> None:
    with pytest.raises(ValidationError):
        SubmitScrapeInput(queries=["dentist"], country="ES", target_leads=0)
    with pytest.raises(ValidationError):
        SubmitScrapeInput(queries=["dentist"], country="ES", target_leads=5001)


def test_missing_api_key_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BASEDONB_API_KEY", raising=False)
    tool = BasedOnBSubmitScrape()
    out = tool.invoke({"queries": ["dentist"], "country": "ES", "target_leads": 10})
    assert "BASEDONB_API_KEY" in out


def test_toolkit_read_only_leaves_out_write_tools() -> None:
    toolkit = BasedOnBToolkit(client=_client(lambda r: httpx.Response(200, json={})), read_only=True)
    names = {tool.name for tool in toolkit.get_tools()}
    assert "basedonb_submit_scrape" not in names
    assert "basedonb_cancel_scrape" not in names
    assert "basedonb_scrape_results" in names

    full = {tool.name for tool in BasedOnBToolkit(client=toolkit.client).get_tools()}
    assert {"basedonb_submit_scrape", "basedonb_cancel_scrape"} <= full
    assert len(full) == 8


def test_api_key_is_not_serialized() -> None:
    tool = BasedOnBSubmitScrape(api_key="bdb_live_secret")
    assert "api_key" not in tool.model_dump()
    assert "bdb_live_secret" not in repr(tool)
    assert "bdb_live_secret" not in str(tool.api_key)


def test_invalid_arguments_are_returned_to_the_model() -> None:
    tool = BasedOnBSubmitScrape(client=_client(lambda r: httpx.Response(202, json=JOB)))
    out = tool.invoke({"queries": ["dentist"], "target_leads": 10})
    assert isinstance(out, str)
    assert "country" in out.lower() or "custom_geo" in out
