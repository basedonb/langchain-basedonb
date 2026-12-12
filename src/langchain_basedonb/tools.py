"""LangChain tools for the BasedOnBusiness API."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langchain_core.tools import BaseTool, BaseToolkit, ToolException
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    ValidationError,
    model_validator,
)

from langchain_basedonb.client import BasedOnBClient, BasedOnBError


def _dump(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _validation_message(error: Exception) -> str:
    """Give the model the reason its arguments were rejected, so it can retry."""
    if isinstance(error, ValidationError):
        reasons = "; ".join(
            f"{'.'.join(str(p) for p in item['loc']) or 'input'}: {item['msg']}"
            for item in error.errors()
        )
        return f"Invalid arguments: {reasons}"
    return f"Invalid arguments: {error}"


class _BasedOnBTool(BaseTool):
    """Shared configuration for every BasedOnBusiness tool."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    api_key: SecretStr | None = Field(default=None, exclude=True)
    """API key. Falls back to the ``BASEDONB_API_KEY`` environment variable."""

    base_url: str | None = Field(default=None, exclude=True)
    """Override for the API base URL (testing only)."""

    client: BasedOnBClient | None = Field(default=None, exclude=True)
    """Pre-built client; takes precedence over ``api_key`` and ``base_url``."""

    handle_tool_error: bool = True
    handle_validation_error: bool | str | Callable[..., str] | None = _validation_message

    _resolved_client: BasedOnBClient | None = PrivateAttr(default=None)

    def _client(self) -> BasedOnBClient:
        if self.client is not None:
            return self.client
        if self._resolved_client is None:
            key = self.api_key.get_secret_value() if self.api_key else None
            try:
                self._resolved_client = BasedOnBClient(api_key=key, base_url=self.base_url)
            except ValueError as exc:
                raise ToolException(str(exc)) from exc
        return self._resolved_client

    def _call(self, fn_name: str, *args: Any, **kwargs: Any) -> str:
        client = self._client()
        try:
            return _dump(getattr(client, fn_name)(*args, **kwargs))
        except BasedOnBError as exc:
            raise ToolException(str(exc)) from exc


# --- Input schemas ---------------------------------------------------------


class SubmitScrapeInput(BaseModel):
    """Input for starting a scrape job."""

    queries: list[str] = Field(
        ...,
        min_length=1,
        max_length=10,
        description=(
            "Google Maps search terms, usually business categories such as "
            "'dentist' or 'coffee shop'. 1 to 10 terms, each up to 100 characters."
        ),
    )
    target_leads: int = Field(
        ...,
        ge=1,
        le=5000,
        description=(
            "Maximum number of businesses to collect (1-5000). This many credits are "
            "reserved when the job starts; unused credits are returned when it ends."
        ),
    )
    country: str | None = Field(
        default=None,
        description=(
            "ISO country code such as 'US', 'ES' or 'TR' (see basedonb_list_countries). "
            "Required unless custom_geo is given; keep it with custom_geo too, since it "
            "labels the job."
        ),
    )
    city: str | None = Field(
        default=None,
        description=(
            "Optional city or town. Leave empty to cover the whole country or state. "
            "With a city, no custom_geo and target_leads of 5 or fewer, each query is "
            "treated as a business name lookup."
        ),
    )
    state: str | None = Field(
        default=None,
        description=(
            "Optional dotted GeoNames state code from basedonb_list_states, for "
            "example 'US.TX'. Use it for US towns with common names."
        ),
    )
    custom_geo: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional GeoJSON Polygon or MultiPolygon that limits the search area, "
            "with [longitude, latitude] coordinates. Replaces country, state and city."
        ),
    )
    idempotency_key: str | None = Field(
        default=None,
        max_length=128,
        description="Optional key; repeating it returns the original job instead of a new one.",
    )

    @model_validator(mode="after")
    def _needs_area(self) -> SubmitScrapeInput:
        if not self.country and not self.custom_geo:
            raise ValueError("Give a country, or a custom_geo polygon.")
        if self.custom_geo is not None and self.custom_geo.get("type") not in (
            "Polygon",
            "MultiPolygon",
        ):
            raise ValueError("custom_geo must be a GeoJSON Polygon or MultiPolygon.")
        for query in self.queries:
            if not query.strip() or len(query) > 100:
                raise ValueError("Each query must be 1 to 100 characters.")
        return self


class ScrapeIdInput(BaseModel):
    """Input that names one scrape job."""

    scrape_id: str = Field(..., description="Job id returned by basedonb_submit_scrape.")


class ScrapeResultsInput(BaseModel):
    """Input for reading one page of results."""

    scrape_id: str = Field(..., description="Job id returned by basedonb_submit_scrape.")
    limit: int = Field(
        default=25, ge=1, le=500, description="Businesses per page (1-500)."
    )
    cursor: str | None = Field(
        default=None,
        description="page.next_cursor from the previous page, to read the next page.",
    )


class ListCountriesInput(BaseModel):
    """Input for listing countries."""

    locale: str = Field(
        default="en", description="Language of the country names, for example 'en' or 'es'."
    )


class ListStatesInput(BaseModel):
    """Input for listing states or provinces."""

    country: str = Field(..., description="ISO country code, for example 'US'.")
    q: str | None = Field(default=None, description="Optional text to filter state names.")
    locale: str = Field(default="en", description="Language of the state names.")


class FindCitiesInput(BaseModel):
    """Input for searching cities."""

    country: str = Field(..., description="ISO country code, for example 'US'.")
    q: str = Field(..., min_length=2, description="At least 2 characters of the city name.")
    state: str | None = Field(
        default=None, description="Optional dotted state code, for example 'US.TX'."
    )
    limit: int = Field(default=10, ge=1, le=50, description="Maximum matches (1-50).")


class NoInput(BaseModel):
    """This tool takes no arguments."""


# --- Tools -----------------------------------------------------------------


class BasedOnBSubmitScrape(_BasedOnBTool):
    """Start a Google Maps lead collection job.

    Setup:
        Install ``langchain-basedonb`` and set ``BASEDONB_API_KEY``.

    Instantiate:
        .. code-block:: python

            from langchain_basedonb import BasedOnBSubmitScrape

            tool = BasedOnBSubmitScrape()

    Invoke:
        .. code-block:: python

            tool.invoke({"queries": ["dentist"], "country": "ES", "city": "Valencia", "target_leads": 50})
    """

    name: str = "basedonb_submit_scrape"
    description: str = (
        "Start a job that collects businesses from Google Maps for one or more "
        "search terms in a country, state, city or drawn polygon. Spends credits: "
        "target_leads credits are reserved and unused ones are returned. Returns the "
        "job with its id and status; poll basedonb_scrape_status until status is "
        "'done', then read basedonb_scrape_results. Search by ZIP code or radius is "
        "not supported; use a city or a polygon."
    )
    args_schema: type[BaseModel] = SubmitScrapeInput

    def _run(
        self,
        queries: list[str],
        target_leads: int,
        country: str | None = None,
        city: str | None = None,
        state: str | None = None,
        custom_geo: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        **_: Any,
    ) -> str:
        return self._call(
            "submit_scrape",
            queries=queries,
            target_leads=target_leads,
            country=country,
            city=city,
            state=state,
            custom_geo=custom_geo,
            idempotency_key=idempotency_key,
        )


class BasedOnBScrapeStatus(_BasedOnBTool):
    """Read the status and progress of a scrape job."""

    name: str = "basedonb_scrape_status"
    description: str = (
        "Get the status (pending, submitted, running, done, failed or cancelled), "
        "progress from 0 to 1, leads_found and credits_charged of a scrape job."
    )
    args_schema: type[BaseModel] = ScrapeIdInput

    def _run(self, scrape_id: str, **_: Any) -> str:
        return self._call("get_scrape", scrape_id)


class BasedOnBScrapeResults(_BasedOnBTool):
    """Read one page of businesses collected by a scrape job."""

    name: str = "basedonb_scrape_results"
    description: str = (
        "Read one page of businesses found by a scrape job: name, category, address, "
        "phone, website, rating, review count, coordinates, business status and, when "
        "enrichment has finished, emails, social profiles and website technology. "
        "Use page.next_cursor to read the next page. Returns an empty page while the "
        "job is still running."
    )
    args_schema: type[BaseModel] = ScrapeResultsInput

    def _run(self, scrape_id: str, limit: int = 25, cursor: str | None = None, **_: Any) -> str:
        return self._call("get_results", scrape_id, limit=limit, cursor=cursor)


class BasedOnBCancelScrape(_BasedOnBTool):
    """Cancel an active scrape job."""

    name: str = "basedonb_cancel_scrape"
    description: str = (
        "Cancel a pending or running scrape job. The whole credit reservation is "
        "refunded and the job delivers no results."
    )
    args_schema: type[BaseModel] = ScrapeIdInput

    def _run(self, scrape_id: str, **_: Any) -> str:
        return self._call("cancel_scrape", scrape_id)


class BasedOnBListCountries(_BasedOnBTool):
    """List the countries the API can search."""

    name: str = "basedonb_list_countries"
    description: str = "List the countries that BasedOnBusiness can search, with their codes."
    args_schema: type[BaseModel] = ListCountriesInput

    def _run(self, locale: str = "en", **_: Any) -> str:
        return self._call("list_countries", locale=locale)


class BasedOnBListStates(_BasedOnBTool):
    """List the states or provinces of a country."""

    name: str = "basedonb_list_states"
    description: str = (
        "List the states, provinces or regions of a country with their dotted codes "
        "(for example 'US.TX'), for use as the state of a scrape."
    )
    args_schema: type[BaseModel] = ListStatesInput

    def _run(self, country: str, q: str | None = None, locale: str = "en", **_: Any) -> str:
        return self._call("list_states", country, q=q, locale=locale)


class BasedOnBFindCities(_BasedOnBTool):
    """Search cities in a country by name."""

    name: str = "basedonb_find_cities"
    description: str = (
        "Search the cities of a country by name to get the exact city and state to "
        "pass to basedonb_submit_scrape."
    )
    args_schema: type[BaseModel] = FindCitiesInput

    def _run(
        self, country: str, q: str, state: str | None = None, limit: int = 10, **_: Any
    ) -> str:
        return self._call("find_cities", country, q, state=state, limit=limit)


class BasedOnBGetCredits(_BasedOnBTool):
    """Read the spendable credit balance."""

    name: str = "basedonb_get_credits"
    description: str = (
        "Get the spendable credit balance (monthly allowance left plus pack credits) "
        "and recent usage. One credit collects one business."
    )
    args_schema: type[BaseModel] = NoInput

    def _run(self, **_: Any) -> str:
        return self._call("get_credits")


_READ_ONLY_TOOLS: tuple[type[_BasedOnBTool], ...] = (
    BasedOnBListCountries,
    BasedOnBListStates,
    BasedOnBFindCities,
    BasedOnBScrapeStatus,
    BasedOnBScrapeResults,
    BasedOnBGetCredits,
)
_WRITE_TOOLS: tuple[type[_BasedOnBTool], ...] = (BasedOnBSubmitScrape, BasedOnBCancelScrape)


class BasedOnBToolkit(BaseToolkit):
    """All BasedOnBusiness tools, sharing one API client.

    Set ``read_only=True`` to leave out the tools that start or cancel jobs
    (and so spend or release credits).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    api_key: SecretStr | None = Field(default=None, exclude=True)
    base_url: str | None = Field(default=None, exclude=True)
    client: BasedOnBClient | None = Field(default=None, exclude=True)
    read_only: bool = False

    def get_tools(self) -> list[BaseTool]:
        client = self.client or BasedOnBClient(
            api_key=self.api_key.get_secret_value() if self.api_key else None,
            base_url=self.base_url,
        )
        classes = _READ_ONLY_TOOLS if self.read_only else _WRITE_TOOLS + _READ_ONLY_TOOLS
        return [cls(client=client) for cls in classes]
