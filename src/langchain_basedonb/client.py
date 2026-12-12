"""Minimal HTTP client for the BasedOnBusiness REST API (v1)."""

from __future__ import annotations

import os
from typing import Any

import httpx

from langchain_basedonb._version import __version__

DEFAULT_BASE_URL = "https://www.basedonb.com/api/v1"
API_KEY_ENV_VAR = "BASEDONB_API_KEY"
BASE_URL_ENV_VAR = "BASEDONB_BASE_URL"


class BasedOnBError(Exception):
    """Raised when the BasedOnBusiness API returns an error response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        retry_after: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.retry_after = retry_after

    def __str__(self) -> str:
        parts = []
        if self.status_code is not None:
            parts.append(f"HTTP {self.status_code}")
        if self.code:
            parts.append(self.code)
        prefix = " ".join(parts)
        text = f"{prefix}: {self.message}" if prefix else self.message
        if self.retry_after:
            text += f" (retry after {self.retry_after} seconds)"
        return text


class BasedOnBClient:
    """Synchronous client for the BasedOnBusiness REST API.

    Create an API key in the BasedOnBusiness dashboard and pass it as
    ``api_key`` or set the ``BASEDONB_API_KEY`` environment variable.
    Keep the key on your server: the API does not allow browser requests.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        key = api_key or os.environ.get(API_KEY_ENV_VAR)
        if not key:
            raise ValueError(
                f"A BasedOnBusiness API key is required. Pass api_key or set "
                f"the {API_KEY_ENV_VAR} environment variable."
            )
        self._api_key = key
        self.base_url = (
            base_url or os.environ.get(BASE_URL_ENV_VAR) or DEFAULT_BASE_URL
        ).rstrip("/")
        self._http = http_client or httpx.Client(timeout=timeout)

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        request_headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
            "User-Agent": f"langchain-basedonb/{__version__}",
        }
        if headers:
            request_headers.update(headers)
        clean_params = (
            {k: v for k, v in params.items() if v is not None} if params else None
        )
        try:
            response = self._http.request(
                method,
                f"{self.base_url}{path}",
                params=clean_params,
                json=json,
                headers=request_headers,
            )
        except httpx.HTTPError as exc:
            raise BasedOnBError(f"Could not reach the BasedOnBusiness API: {exc}") from exc

        if response.status_code >= 400:
            code: str | None = None
            message = response.text or response.reason_phrase
            try:
                payload = response.json()
                error = payload.get("error") if isinstance(payload, dict) else None
                if isinstance(error, dict):
                    code = error.get("code")
                    message = error.get("message") or message
            except ValueError:
                pass
            raise BasedOnBError(
                message,
                status_code=response.status_code,
                code=code,
                retry_after=response.headers.get("Retry-After"),
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise BasedOnBError(
                "The BasedOnBusiness API returned a response that is not JSON.",
                status_code=response.status_code,
            ) from exc
        return data if isinstance(data, dict) else {"data": data}

    def submit_scrape(
        self,
        *,
        queries: list[str],
        target_leads: int,
        country: str | None = None,
        city: str | None = None,
        state: str | None = None,
        custom_geo: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Start a scrape job. Reserves ``target_leads`` credits."""
        body: dict[str, Any] = {"queries": queries, "target_leads": target_leads}
        if country:
            body["country"] = country
        if city:
            body["city"] = city
        if state:
            body["state"] = state
        if custom_geo:
            body["custom_geo"] = custom_geo
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        return self._request("POST", "/scrapes", json=body, headers=headers)

    def get_scrape(self, scrape_id: str) -> dict[str, Any]:
        """Return a job's status and progress."""
        return self._request("GET", f"/scrapes/{scrape_id}")

    def get_results(
        self, scrape_id: str, *, limit: int | None = None, cursor: str | None = None
    ) -> dict[str, Any]:
        """Return one page of a job's results."""
        return self._request(
            "GET",
            f"/scrapes/{scrape_id}/results",
            params={"limit": limit, "cursor": cursor},
        )

    def cancel_scrape(self, scrape_id: str) -> dict[str, Any]:
        """Cancel an active job. The reservation is refunded and no results are delivered."""
        return self._request("POST", f"/scrapes/{scrape_id}/cancel")

    def list_scrapes(
        self, *, limit: int | None = None, cursor: str | None = None
    ) -> dict[str, Any]:
        """List recent jobs, newest first."""
        return self._request("GET", "/scrapes", params={"limit": limit, "cursor": cursor})

    def list_countries(self, *, locale: str | None = None) -> dict[str, Any]:
        """List supported countries."""
        return self._request("GET", "/geodata/countries", params={"locale": locale})

    def list_states(
        self, country: str, *, q: str | None = None, locale: str | None = None
    ) -> dict[str, Any]:
        """List the states or provinces of a country."""
        return self._request(
            "GET", "/geodata/states", params={"country": country, "q": q, "locale": locale}
        )

    def find_cities(
        self,
        country: str,
        q: str,
        *,
        state: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Search cities in a country by name."""
        return self._request(
            "GET",
            "/geodata/cities",
            params={"country": country, "q": q, "state": state, "limit": limit},
        )

    def get_credits(self) -> dict[str, Any]:
        """Return the spendable credit balance and recent usage."""
        return self._request("GET", "/credits")

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> BasedOnBClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
